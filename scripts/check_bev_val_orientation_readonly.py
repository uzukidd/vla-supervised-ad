"""Read-only orientation audit for scene0003; no dataset or model edits."""
import json
from pathlib import Path
import numpy as np
root=Path('/mnt/d/wsl_workplace/vla-supervised-ad')
frame=json.loads((root/'output/bev_dataset/20261026_095449_949291_60a8/frames/fd8420396768425eabec9bdddf7e64b6/frame.json').read_text(encoding='utf-8'))
G=np.asarray(frame['grid_to_global'],float)
L=np.asarray(frame['lidar_to_global'],float)
T=np.linalg.inv(G)@L
front=next(c for c in frame['cameras'] if c['channel']=='CAM_FRONT')
C=np.asarray(front['camera_to_global'],float)
front_ego=np.linalg.inv(G)@C
front_lidar=np.linalg.inv(L)@C
# Plane global Z=0: lidar z = -(L20*x + L21*y + L23)/L22.
plane=np.array([[1.,0.,0.],[0.,1.,0.],[-L[2,0]/L[2,2],-L[2,1]/L[2,2],-L[2,3]/L[2,2]],[0.,0.,1.]])
A=(T@plane)[[0,1,3],:]
result={'scene':frame['scene'],'sample_token':frame['sample_token'],
        'lidar_to_ego_yaw_4x4':T.tolist(),
        'lidar_positive_X_in_ego':T[:3,0].tolist(),'lidar_positive_Y_in_ego':T[:3,1].tolist(),
        'native_X_yaw_in_ego_degrees':float(np.degrees(np.arctan2(T[1,0],T[0,0]))),
        'native_Y_yaw_in_ego_degrees':float(np.degrees(np.arctan2(T[1,1],T[0,1]))),
        'front_camera_positive_Z_in_ego':front_ego[:3,2].tolist(),
        'front_camera_positive_Z_horizontal_unit_ego':(front_ego[:2,2]/np.linalg.norm(front_ego[:2,2])).tolist(),
        'front_camera_yaw_in_ego_degrees':float(np.degrees(np.arctan2(front_ego[1,2],front_ego[0,2]))),
        'front_camera_positive_Z_in_lidar':front_lidar[:3,2].tolist(),
        'ego_forward_in_lidar':(np.linalg.inv(T)[:3,:3]@np.array([1.,0.,0.])).tolist(),
        'native_xy_to_ego_xy_globalZ0_affine3x3':A.tolist(),
        'ego_xy_to_native_xy_globalZ0_affine3x3':np.linalg.inv(A).tolist(),
        'ego_origin_in_native_plane_xy':(np.linalg.inv(A)@np.array([0.,0.,1.])).tolist(),
        'current_native_doubleflip_ego_forward_screen_direction_dxdy':[-float(front_lidar[1,2]),-float(front_lidar[0,2])]}
print(json.dumps(result,indent=2))
