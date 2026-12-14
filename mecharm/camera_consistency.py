"""Stationary LEGO / wrist-camera calibration and held-out pose validation.

collect --execute moves the ARM only, with open jaws; never closes or drives AGV.
plan and fit send no movement commands. All observations use the same RGB-D estimator.
"""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import json
from pathlib import Path
from time import sleep,monotonic
import subprocess
import numpy as np
import config
from arm_controller import ArmController,ArmError,rotation_from_rpy,wrap
from camera_geometry import MODEL,fit_stationary_target,mapped_points
from angle_experiment import FrameRecorder,write_json


def matrix(pose):
    t=np.eye(4);t[:3,:3]=rotation_from_rpy(pose[3:]);t[:3,3]=pose[:3]
    return t


def requested_views(base):
    # Roles are fixed before collecting any observations. Validation views are
    # not used in fitting, nor silently replaced after an image failure.
    changes=[('train',[0,0,0,0,0,0]),('train',[15,0,0,0,0,0]),
        ('train',[0,-15,0,0,0,0]),('train',[0,0,25,0,0,0]),
        ('train',[0,0,8,12,0,0]),('train',[0,0,8,-12,0,0]),
        ('train',[0,0,8,0,12,0]),('train',[0,0,8,0,-12,0]),
        ('train',[0,0,12,0,0,15]),('train',[-10,8,15,0,0,-15]),
        ('train',[8,-8,10,8,8,0]),
        ('validation',[-8,6,12,5,-6,7]),
        ('validation',[6,-8,18,-7,4,-6]),
        ('validation',[-6,-6,5,6,5,-7])]
    views=[]
    for i,(role,change) in enumerate(changes):
        pose=np.asarray(base,dtype=float)+change;pose[3:]=wrap(pose[3:])
        views.append(dict(index=i,role=role,requested_pose=pose.tolist()))
    return views


def statistics(samples,mount,target=None):
    poses=[s['flange_to_base'] for s in samples];points=[s['camera_mm'] for s in samples]
    world=mapped_points(poses,points,np.asarray(mount))
    center=np.median(world,axis=0) if target is None else np.asarray(target)
    error=world-center
    pair=world[:,None,:]-world[None,:,:]
    return dict(points_base_mm=world.tolist(),center_base_mm=center.tolist(),errors_mm=error.tolist(),
        rms_mm=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),
        max_error_mm=float(np.max(np.linalg.norm(error,axis=1))),
        max_pair_xy_mm=float(np.max(np.linalg.norm(pair[:,:,:2],axis=2))),
        z_range_mm=float(np.ptp(world[:,2])),max_abs_z_error_mm=float(np.max(np.abs(error[:,2]))))


def plan(args):
    views=requested_views(args.base_pose)
    with ArmController('plan') as arm:
        arm.check_ready();seed=np.asarray(arm.client.get_angles())
        for item in views:
            try:
                pose=np.asarray(item['requested_pose']);q=arm.solve(pose,seed,'Camera consistency endpoint')
                if arm.gripper_tip(pose)[2]<args.minimum_tip_z+10.:
                    raise RuntimeError('Endpoint has insufficient tip clearance')
                item.update(available=True,nominal_angles=q.tolist());seed=q
            except Exception as error:item.update(available=False,error=str(error))
    write_json(args.output/'plan.json',views)
    print(json.dumps([{k:v for k,v in x.items() if k!='nominal_angles'} for x in views]),flush=True)
    return views


def move_camera_pose(arm,pose,floor,stage,on_recovery):
    from lego_hover import stable_pose
    for attempt in range(3):
        seed=np.asarray(arm.client.get_angles());q=arm.solve(pose,seed,stage)
        for fraction in np.linspace(0.,1.,25):
            p=np.asarray(arm.client.angles_to_coords((seed+fraction*(q-seed)).tolist()))
            if p.shape!=(6,) or arm.gripper_tip(p)[2]<floor+1.:
                raise RuntimeError(stage+' joint path lacks clearance')
        try:
            arm.client.send_angles(q.tolist(),5,_async=True);sleep(.35)
            arm.stopped_tip_pose(floor,stage)
            arm.move_tip_level(arm.gripper_tip(pose),pose[3:],floor,stage,
                               horizontal_limit=3.,height_limit=3.,angle_limit=1.5,attempts=4)
            return
        except ArmError as error:
            # Never continue a movement with missing feedback. Stop first and
            # retry only this specific read failure, in the elevated survey area.
            if '爪先の移動状態を取得できません' not in str(error):raise
            arm.stop()
            stopped=stable_pose(arm)
            on_recovery(dict(stage=stage,attempt=attempt+1,error=str(error),stopped_pose=stopped.tolist()))
            if arm.gripper_tip(stopped)[2]<floor+1. or attempt==2:raise


def collect(args):
    if not args.execute:raise ValueError('collect needs --execute; use plan for read-only checks')
    views=plan(args)
    if any(not v['available'] for v in views if v['role']=='validation'):
        raise RuntimeError('A planned validation pose is unavailable; no movement started')
    if sum(v['available'] and v['role']=='train' for v in views)<6:
        raise RuntimeError('Insufficient training poses; no movement started')
    from camera_controller import CameraController
    from center_grasp import observe_center
    from lego_hover import stable_pose
    from main import arm_motion
    receipt=args.output/'observations.json'
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[1],text=True).strip()
    if receipt.exists():
        if not args.resume:raise ValueError('Observation file already exists; choose a fresh directory or --resume')
        data=json.loads(receipt.read_text(encoding='utf-8'))
        if (data['model']!=MODEL or data['status'] not in ('failed','interrupted')
                or data['minimum_tip_z_mm']!=args.minimum_tip_z
                or len(data['planned'])!=len(views)
                or any(a['role']!=b['role'] or not np.allclose(a['requested_pose'],b['requested_pose'])
                       for a,b in zip(data['planned'],views))):
            raise ValueError('Resume geometry differs from the original dataset')
        write_json(args.output/('observations_failed_'+datetime.now().strftime('%H%M%S')+'.json'),data)
        data.setdefault('previous_failures',[]).append(dict(status=data['status'],error=data.get('error'),stage=data.get('stage')))
        data.pop('error',None);data['status']='started'
    else:
        data=dict(model=MODEL,time_utc=datetime.now(timezone.utc).isoformat(),samples=[],planned=views,
                  close_commands=0,agv_motion=False,minimum_tip_z_mm=args.minimum_tip_z,status='started')
    data.setdefault('sessions',[]).append(dict(revision=revision,time_utc=datetime.now(timezone.utc).isoformat(),resume=args.resume))
    completed={s['index'] for s in data['samples']}
    previous_motion=data.get('linear_motion_measurements',[])
    config.MOVE_SPEED=5;config.LINEAR_SPEED=3;config.MOTION_TIMEOUT_S=60.;config.GRASP_TIP_DEPTH_MM=8.
    data['post_move_settle_wait_s']=2.
    write_json(receipt,data)
    try:
        drive=None
        if args.agv_check:
            from angle_experiment import DockerAgv
            import uuid
            drive=DockerAgv(args,'camera-check-'+uuid.uuid4().hex)
            before=drive.call('snapshot')
            if 'agv_before' in data:
                from angle_geometry import body_displacement
                shift,yaw=body_displacement(data['agv_before']['current'],before['current'])
                if np.linalg.norm(shift)>.001 or abs(yaw)>np.radians(.2):
                    raise RuntimeError('AGV origin changed; do not resume this dataset')
            else:data['agv_before']=before
            if before['driver']['allow_motion'] is not False:
                raise RuntimeError('AGV must remain disabled during the camera calibration')
        with ArmController('execute') as arm,arm_motion(arm):
            arm.check_ready()
            if arm.camera_to_flange is None:raise RuntimeError('Wrist camera required')
            if 'initial_mount' in data and not np.allclose(data['initial_mount'],arm.camera_to_flange):
                raise RuntimeError('Camera mount changed; do not resume this dataset')
            data.setdefault('initial_mount',arm.camera_to_flange.copy());data.setdefault('initial_pose',stable_pose(arm))
            if arm.client.is_gripper_moving()!=0 or abs(arm.client.get_gripper_value(1)-100)>5:
                raise RuntimeError('Jaws must already be open before this test')
            # Initial setup retreat is complete before the stationary-target observations start.
            start=stable_pose(arm);origin=arm.gripper_tip(start)
            for step in range(4):
                actual=stable_pose(arm);tip=arm.gripper_tip(actual)
                if tip[2]>=args.minimum_tip_z+10.:break
                point=origin.copy();point[2]=min(tip[2]+30.,args.minimum_tip_z+20.)
                arm.move_tip_level(point,start[3:],tip[2]-2.,'Open-jaw setup retreat',
                                   horizontal_limit=8.,height_limit=3.,angle_limit=4.,attempts=4)
            if arm.gripper_tip(stable_pose(arm))[2]<args.minimum_tip_z+10.:
                raise RuntimeError('Setup retreat did not establish clearance')
            for item in views:
                if not item['available'] or item['index'] in completed:continue
                pose=np.asarray(item['requested_pose']);stage='Consistency pose %02d'%item['index']
                data['stage']=stage;write_json(receipt,data)
                def recovery(value):
                    data.setdefault('read_recoveries',[]).append(value);write_json(receipt,data)
                    print('STOPPED_READ_RETRY',stage,value['attempt'],flush=True)
                move_camera_pose(arm,pose,args.minimum_tip_z,stage,recovery)
                # Stopped servo feedback can still settle after the endpoint
                # check. This wait does not replace or relax observe_center's
                # independent before/after stationary-pose checks.
                sleep(data['post_move_settle_wait_s'])
                seed=np.asarray(arm.client.get_angles());arm.poses['SEARCH_ANGLES']=seed
                directory=args.output/('view_%02d'%item['index']);attempt=1
                while directory.exists():
                    attempt+=1;directory=args.output/('view_%02d_attempt_%02d'%(item['index'],attempt))
                recorder=FrameRecorder(directory)
                sample=dict(index=item['index'],role=item['role'],requested_pose=item['requested_pose'])
                sample['directory']=directory.name
                try:
                    camera=CameraController(args.color,args.shape)
                    actual,target,gravity=observe_center(camera,arm,seed,on_frame=recorder,max_imu_windows=3)
                    sample.update(status='observed',actual_flange_pose=actual,angles=arm.client.get_angles(),
                        flange_to_base=matrix(actual),camera_mm=target.camera_mm,gravity_camera=gravity,
                        target=asdict(target),frames=recorder.count,imu_failures=recorder.imu_failures)
                except ArmError:
                    raise
                except (RuntimeError,ValueError) as error:
                    # Camera/data failures remain visible, including failed validation views.
                    sample.update(status='image_failed',error=str(error),actual_flange_pose=stable_pose(arm))
                data['samples'].append(sample);write_json(receipt,data)
                print('OBSERVATION',item['index'],item['role'],sample['status'],sample.get('error',''),flush=True)
            data['final_pose']=stable_pose(arm)
            if drive is not None:
                from angle_geometry import body_displacement
                data['agv_after']=drive.call('inspect')
                shift,yaw=body_displacement(data['agv_before']['current'],data['agv_after']['current'])
                if (np.linalg.norm(shift)>.001 or abs(yaw)>np.radians(.2)
                        or data['agv_after']['driver']['allow_motion'] is not False):
                    raise RuntimeError('AGV moved or became enabled during the calibration')
            data['status']='collected'
    except (Exception,KeyboardInterrupt) as error:
        data['status']='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed'
        data['error']=str(error) or type(error).__name__
        raise
    finally:
        if 'arm' in locals():data['linear_motion_measurements']=previous_motion+getattr(arm,'linear_motion_measurements',[])
        write_json(receipt,data)
    return data


def fit(args):
    data=json.loads((args.output/'observations.json').read_text(encoding='utf-8'))
    training=[s for s in data['samples'] if s['role']=='train' and s['status']=='observed']
    validation=[s for s in data['samples'] if s['role']=='validation' and s['status']=='observed']
    planned_validation=sum(x['role']=='validation' and x['available'] for x in data['planned'])
    report=dict(passed=False,xy_pair_limit_mm=3.,z_range_limit_mm=2.,
                training_count=len(training),validation_count=len(validation),planned_validation=planned_validation)
    candidate=None
    try:
        if data['status']!='collected':raise RuntimeError('Collection did not finish normally')
        candidate=fit_stationary_target([s['flange_to_base'] for s in training],
                                        [s['camera_mm'] for s in training],data['initial_mount'])
        report['unified_nominal']=statistics(training+validation,data['initial_mount'])
        report['training']=statistics(training,candidate['camera_to_flange'],candidate['target_base_mm'])
        if len(validation)<3 or len(validation)!=planned_validation:
            raise RuntimeError('Every planned validation image is required')
        report['validation']=statistics(validation,candidate['camera_to_flange'],candidate['target_base_mm'])
        report['all_views']=statistics(training+validation,candidate['camera_to_flange'],candidate['target_base_mm'])
        direction=np.asarray([np.asarray(s['flange_to_base'])[:3,:3]@
            np.asarray(candidate['camera_to_flange'])[:3,:3]@s['gravity_camera'] for s in training+validation])
        mean=np.mean(direction,axis=0);mean/=np.linalg.norm(mean)
        gravity_spread=np.degrees(np.arccos(np.clip(direction@mean,-1.,1.)))
        report['imu_max_direction_spread_deg']=float(max(gravity_spread))
        stats=report['all_views']
        report['passed']=bool(stats['max_pair_xy_mm']<=3. and stats['z_range_mm']<=2.
                              and report['validation']['max_error_mm']<=3. and max(gravity_spread)<=3.)
        candidate['validated']=report['passed'];candidate['validation']=report
        if not report['passed']:report['error']='Pose consistency did not meet the existing grasp tolerances; no grip allowed'
    except Exception as error:report['error']=str(error)
    if candidate is not None:write_json(args.output/'camera_mount_candidate.json',candidate)
    write_json(args.output/'validation_report.json',report)
    import csv
    with (args.output/'points.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['view','role','status','x_mm','y_mm','z_mm'])
        for s in data['samples']:
            p=mapped_points([s['flange_to_base']],[s['camera_mm']],np.asarray(candidate['camera_to_flange']))[0] if candidate is not None and s['status']=='observed' else [None]*3
            writer.writerow([s['index'],s['role'],s['status'],*p])
    if candidate is not None and training and validation:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        samples=training+validation
        for label,mount in [('Unified initial',data['initial_mount']),('Fitted rigid',candidate['camera_to_flange'])]:
            st=statistics(samples,mount);points=np.asarray(st['points_base_mm'])-st['center_base_mm']
            for k,ax in enumerate(axes):ax.plot([s['index'] for s in samples],points[:,k],'o-',label=label)
        for k,ax in enumerate(axes):
            ax.set(xlabel='View index (11+ are held out)',ylabel='Deviation from group median (mm)',title='XYZ'[k]);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Stationary target pose consistency; no independent absolute accuracy claim')
        fig.tight_layout();fig.savefig(args.output/'pose_consistency.png',dpi=160);plt.close(fig)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report['passed']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['plan','collect','fit'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--base-pose',type=float,nargs=6)
    parser.add_argument('--minimum-tip-z',type=float,default=-40.)
    parser.add_argument('--color',default='yellow',choices=config.TARGET_COLORS)
    parser.add_argument('--shape',default='LEGO_2_4',choices=config.TARGET_SHAPES)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--agv-check',action='store_true')
    parser.add_argument('--container',default='ros2_galactic')
    parser.add_argument('--docker-repo',default='/root/git/mypalletizer-and-myagv')
    parser.add_argument('--ros-rmw',default='rmw_cyclonedds_cpp')
    parser.add_argument('--cyclonedds-uri',default='file:///tmp/angle_dec14_cyclone.xml')
    parser.add_argument('--agv-speed',type=float,default=.01)
    args=parser.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    if args.command!='fit' and (args.base_pose is None or not np.isfinite(args.base_pose).all()):
        raise ValueError('Six finite base-pose values are required')
    if not np.isfinite(args.minimum_tip_z):raise ValueError('Invalid tip height floor')
    if args.command=='plan':plan(args);return 0
    if args.command=='collect':collect(args);return 0
    return 0 if fit(args) else 1


if __name__=='__main__':raise SystemExit(main())
