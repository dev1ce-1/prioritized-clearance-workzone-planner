"""Shared 5 Hz planning, 50 Hz execution, and independent truth-only scoring."""
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .geometry import CERT, FRONT, HARD, RADIUS, Pose, State, WHEELBASE, pose_distance, step, truth_polygons
from .path_planners import plan_path
from .speed_planner import BRAKE, LAT_LIMIT, braking_backup, solve_speed, verified_brake_sequence
from .observed_sweep import arc_observed_safe, path_observed_clearance
from .geometry import worker_interval_deficit
from .werling_planner import plan_werling

PLAN_DT=.20
SIM_DT=.02
PLAN_TICKS=round(PLAN_DT/SIM_DT)
MAX_TIME=30.
GOAL=60.
INITIAL_SPEED=4.
STOP_CONFIRM=1.
RESULTS=('primary_success','collision','hard_margin_violation','correct_stop','false_rejection','timeout')


@dataclass
class Simulation:
    summary: dict
    replan_log: list
    trace: list


def steer_command(path,state):
    y,p,_,_=path.evaluate(state.pose.x)
    h=np.arctan(p)
    # A held steering command approximates the average curvature over the
    # 50 Hz step. Use midpoint feedforward and present-state feedback.
    ahead=state.pose.x+.5*SIM_DT*state.speed*np.cos(state.pose.yaw)
    _,p_mid,a_mid,_=path.evaluate(ahead)
    k=a_mid/(1.+p_mid*p_mid)**1.5
    correction=.20*(y-state.pose.y)+.90*(h-state.pose.yaw)
    return float(np.arctan(WHEELBASE*(k+correction)))


def verified_cycle(state,observation,path,profile):
    """Verify the next execution cycle and reserve a complete braking escape."""
    proposal=[]
    current=state
    for _ in range(PLAN_TICKS):
        steer=steer_command(path,current)
        accel=profile.command(current.pose.x,current.speed,SIM_DT)
        nxt,arc=step(current,steer,accel,SIM_DT)
        if max(current.speed,nxt.speed)**2*abs(arc.curvature)>LAT_LIMIT+1e-6:
            return None,None,'execution_lateral_acceleration'
        if not arc_observed_safe(arc,observation):
            return None,None,'execution_observed_sweep'
        proposal.append((steer,accel))
        current=nxt
    reserve=braking_backup(current,observation,SIM_DT,lambda s:steer_command(path,s))
    if reserve is None:
        return None,None,'no_verified_braking_escape'
    return proposal,reserve,'tracking'


@dataclass
class Accepted:
    path: object
    profile: object
    terminal_stop: bool


def verify_previous(previous,state,observation):
    if previous is None:
        return None,None,None,'no_previous_trajectory'
    try:
        path=previous.path.suffix(state.pose.x)
    except ValueError:
        return None,None,None,'previous_trajectory_exhausted'
    verified=path.observed_safe(observation) if hasattr(path,'observed_safe') else (
        np.min(path_observed_clearance(path,observation)[0])>=HARD-CERT)
    if not verified:
        return None,None,None,'previous_observed_sweep'
    ticket=solve_speed(path,state.speed,previous.terminal_stop,reference_profile=previous.profile)
    if ticket.profile is None:
        return None,None,None,'previous_'+ticket.reason
    command,reserve,reason=verified_cycle(state,observation,path,ticket.profile)
    if command is None:
        return None,None,None,'previous_'+reason
    return command,reserve,Accepted(path,ticket.profile,previous.terminal_stop),'continue_prev'


def jerk_stats(trace,key):
    vals=np.asarray([row[key] for row in trace])
    j=np.diff(np.r_[0.,vals])/SIM_DT
    return float(np.sqrt(np.mean(j*j))),float(np.max(abs(j)))


def simulate(layout,observation,method,parameter,enable_continuation=True,lookahead_m=60.,
             observation_at=None):
    continuous_truth,workers=truth_polygons(layout)
    state=State(Pose(0.,0.,0.),INITIAL_SPEED,0.)
    trace,replans=[],[]
    initial=observation if observation_at is None else observation_at(0)
    reserved=braking_backup(state,initial,SIM_DT)
    previous=None
    next_reserved=[]
    command=[]
    phase='tracking'
    reasons=Counter()
    worst={k:0. for k in workers}
    worst_upper={k:0. for k in workers}
    worker_steps={k:0 for k in workers}
    min_lower=min_upper=pose_distance(state.pose,continuous_truth)
    outcome=None
    rest_ticks=0
    collision_seen=hard_seen=False
    blocked=layout.get('blocked',False)

    for tick in range(round(MAX_TIME/SIM_DT)):
        if tick%PLAN_TICKS==0:
            t=perf_counter()
            frame=observation if observation_at is None else observation_at(tick//PLAN_TICKS)
            preview=(frame if lookahead_m>=GOAL-state.pose.x else
                     frame.restrict(state.pose.x+lookahead_m+FRONT+HARD+.06))
            speed_reason=''
            continuation_reason=''
            speed_unreachable=False
            used_verified_brake=False
            emergency=False
            ticket=None
            command=None
            native=False
            if method=='B1':
                plan=plan_werling(preview,state,parameter,verified_cycle,GOAL,
                                  trace[-1]['accel_x'] if trace else 0.)
                new_reason=plan.reason
                command,next_reserved=plan.commands,plan.reserve
                if command is not None:
                    previous=Accepted(plan.path,plan.profile,plan.terminal_stop)
                    speed_reason='native_polynomial'
                    native=True
            else:
                plan=plan_path(preview,state,method,parameter,GOAL)
                new_reason=plan.reason
                if plan.path is not None:
                    ticket=solve_speed(plan.path,state.speed,plan.terminal_stop)
                    speed_reason=ticket.reason
                    if ticket.profile is not None:
                        command,next_reserved,new_reason=verified_cycle(state,preview,plan.path,ticket.profile)
                        if command is not None:
                            previous=Accepted(plan.path,ticket.profile,plan.terminal_stop)
                    else:
                        new_reason=ticket.reason
                        speed_unreachable=ticket.reason=='initial_speed_above_backwards_envelope'
            phase=new_reason
            if command is None and enable_continuation:
                command,next_reserved,accepted,continuation_reason=verify_previous(previous,state,preview)
                if accepted is not None:
                    previous=accepted
                    phase='continue_prev'
            if command is None:
                emergency=state.speed>1e-9
                if not verified_brake_sequence(state,preview,reserved,SIM_DT):
                    reserved=braking_backup(state,preview,SIM_DT)
                used_verified_brake=reserved is not None
                if used_verified_brake:
                    command=reserved[:PLAN_TICKS]
                    next_reserved=reserved[PLAN_TICKS:]
                    command=command+[(0.,0.)]*(PLAN_TICKS-len(command))
                    phase='emergency_brake' if emergency else 'verified_hold'
                else:
                    command=[(state.steer,-BRAKE)]*PLAN_TICKS
                    next_reserved=None
                    phase='uncertified_emergency'
            dt_ms=1000.*(perf_counter()-t)
            reasons[phase]+=1
            replans.append(dict(t_s=tick*SIM_DT,x_m=state.pose.x,y_m=state.pose.y,
                                yaw_rad=state.pose.yaw,steer_rad=state.steer,
                                speed_mps=state.speed,reason=phase,path_reason=plan.reason,
                                new_candidate_reason=new_reason,continuation_reason=continuation_reason,
                                speed_reason=speed_reason,speed_unreachable=speed_unreachable,
                                native_profile=native,native_sampled=getattr(plan,'sampled',0),
                                native_dynamic_pass=getattr(plan,'dynamics_pass',0),
                                native_sweep_checks=getattr(plan,'sweep_checks',0),
                                speed_limit_constraint=None if ticket is None else ticket.limiting_constraint,
                                speed_limit_s_m=None if ticket is None else ticket.limiting_station,
                                available_initial_speed=None if ticket is None else np.sqrt(ticket.initial_cap_b),
                                continued_previous=phase=='continue_prev',emergency_brake=emergency,
                                verified_brake=used_verified_brake,unverified_brake=phase=='uncertified_emergency',
                                tightening_rounds=plan.tightening_rounds,terminal_stop=plan.terminal_stop,
                                deadline_miss=dt_ms>1000*PLAN_DT,latency_ms=dt_ms))
        target,accel=command[tick%PLAN_TICKS]
        before=state
        state,arc=step(before,target,accel,SIM_DT)
        if (tick+1)%PLAN_TICKS==0:
            reserved=next_reserved
        swept=arc.clearance(continuous_truth)
        min_lower=min(min_lower,swept.lower)
        min_upper=min(min_upper,swept.upper)
        collision_seen=collision_seen or swept.collision
        hard_seen=hard_seen or not swept.hard_ok
        for gate,w in workers.items():
            # Every corner is at most RADIUS from the rear axle, and the
            # axle travels at most arc.length during the step.
            if arc.start.x+RADIUS+arc.length<w.bounds[0] or arc.start.x-RADIUS-arc.length>w.bounds[2]:
                continue
            d=worker_interval_deficit(arc,w)
            if d is not None:
                worst[gate]=max(worst[gate],d[0])
                worst_upper[gate]=max(worst_upper[gate],d[1])
                worker_steps[gate]+=1
        now=(tick+1)*SIM_DT
        trace.append(dict(t_s=now,x_m=state.pose.x,y_m=state.pose.y,yaw_rad=state.pose.yaw,
                          speed_mps=state.speed,steer_rad=state.steer,
                          accel_x=(state.speed-before.speed)/SIM_DT,
                          accel_y=state.speed**2*arc.curvature,
                          min_dist_step_lower_m=swept.lower,min_dist_step_upper_m=swept.upper,
                          steering_rate_rps=(state.steer-before.steer)/SIM_DT,phase=phase))
        rest_ticks=rest_ticks+1 if state.speed<.03 else 0
        if collision_seen:
            outcome='collision'
        elif state.pose.x>=GOAL:
            outcome='hard_margin_violation' if hard_seen else 'primary_success'
        elif rest_ticks>=round(STOP_CONFIRM/SIM_DT):
            outcome=('hard_margin_violation' if hard_seen else 'correct_stop' if blocked else 'false_rejection')
        if outcome is not None:
            break

    if outcome is None:
        outcome='hard_margin_violation' if hard_seen else 'timeout'
    assert outcome in RESULTS
    lon_rms,lon_peak=jerk_stats(trace,'accel_x')
    lat_rms,lat_peak=jerk_stats(trace,'accel_y')
    latency=[r['latency_ms'] for r in replans]
    reached=state.pose.x>=GOAL
    entered=[v for k,v in worst.items() if worker_steps[k]]
    return Simulation(dict(layout=layout['name'],method=method,parameter=parameter,lookahead_m=lookahead_m,status=outcome,
                           primary_success=outcome=='primary_success',elapsed_s=trace[-1]['t_s'],
                           passage_s=trace[-1]['t_s'] if reached else None,
                           end_x_m=state.pose.x,end_y_m=state.pose.y,end_speed_mps=state.speed,
                           min_truth_m=min_upper,min_truth_lower_m=min_lower,collision=collision_seen,
                           hard_intrusion=hard_seen,D_H_exec_cm=100*max(entered) if entered else None,
                           D_H_exec_upper_cm=100*max(worst_upper.values()) if entered else None,
                           D_H1_exec_cm=100*worst[1] if worker_steps.get(1,0) else None,
                           D_H2_exec_cm=100*worst[2] if worker_steps.get(2,0) else None,
                           worker1_steps=worker_steps.get(1,0),worker2_steps=worker_steps.get(2,0),
                           jerk_lon_rms=lon_rms,jerk_lon_peak=lon_peak,
                           jerk_lat_rms=lat_rms,jerk_lat_peak=lat_peak,
                           speed_unreachable_cycles=sum(r['speed_unreachable'] for r in replans),
                           unverified_brake_cycles=sum(r['unverified_brake'] for r in replans),
                           verified_brake_cycles=sum(r['verified_brake'] for r in replans),
                           continue_prev_count=sum(r['continued_previous'] for r in replans),
                           native_cycles=sum(r['native_profile'] for r in replans),
                           native_sampled_max=max(r['native_sampled'] for r in replans),
                           native_sampled_mean=np.mean([r['native_sampled'] for r in replans]),
                           native_sweep_checks_mean=np.mean([r['native_sweep_checks'] for r in replans]),
                           emergency_brake_count=sum(r['emergency_brake'] for r in replans),
                           replans=len(replans),P50_ms=float(np.percentile(latency,50)),
                           P95_ms=float(np.percentile(latency,95)),deadline_misses=sum(r['deadline_miss'] for r in replans),
                           phase_counts=dict(reasons)),replans,trace)
