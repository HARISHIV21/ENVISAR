import json
import numpy as np
from PIL import Image
from src.physical.session import load_frame
from src.physical.pointcloud import depth_to_point_cloud
from src.physical.analysis import verify_cross_view


def make_view(tmp_path, name, label='bin', handle=True, x=0.0):
    p=tmp_path/name; p.mkdir()
    rgb=np.zeros((8,10,3),dtype=np.uint8); rgb[...,0]=120
    depth=np.full((8,10),1000,dtype=np.uint16)
    Image.fromarray(rgb).save(p/'rgb.png'); Image.fromarray(depth).save(p/'depth.png')
    mask=np.ones((8,10),dtype=np.uint8)*255
    Image.fromarray(mask).save(p/'target_mask.png')
    if handle: Image.fromarray(mask).save(p/'handle_mask.png')
    meta={'depth_scale':0.001,'intrinsics':{'fx':10,'fy':10,'cx':4.5,'cy':3.5},
          'camera_to_world':[[1,0,0,x],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
          'observed_label':label}
    (p/'camera.json').write_text(json.dumps(meta))
    return load_frame(p)


def test_depth_projection_metric_and_color():
    d=np.ones((2,2),dtype=float)
    rgb=np.full((2,2,3),[1,2,3],dtype=np.uint8)
    pts,col=depth_to_point_cloud(d,rgb,{'fx':1,'fy':1,'cx':0,'cy':0},stride=1)
    assert pts.shape==(4,3) and np.allclose(pts[0],[0,0,1])
    assert np.array_equal(col[0],[1,2,3])


def test_load_frame_depth_scale_and_mask(tmp_path):
    f=make_view(tmp_path,'view_00')
    assert np.isclose(f.depth_m.mean(),1.0)
    assert f.target_mask.all() and f.handle_mask.all()


def test_cross_view_confirmation_and_contradiction(tmp_path):
    a=make_view(tmp_path,'view_00')
    b=make_view(tmp_path,'view_01')
    assert verify_cross_view(a,b)['decision']=='CONFIRMED'
    c=make_view(tmp_path,'view_02',label='different')
    assert verify_cross_view(a,c)['decision']=='CONTRADICTED'


def test_spot_adapter_is_dry_run_by_default():
    from src.physical.spot import execute_body_relative_step
    result=execute_body_relative_step(0.2,0.0,0.0)
    assert result['status']=='DRY_RUN'


def test_missing_detector_checkpoint_fails_clearly():
    from src.physical.detector import segment_target
    import pytest
    with pytest.raises(FileNotFoundError):
        segment_target(np.zeros((8,8,3),dtype=np.uint8), '/not/a/model.pt')


def test_analysis_estimates_object_frame_when_target_mask_present(tmp_path):
    from src.physical.analysis import analyse_view
    p=tmp_path/'view_large'; p.mkdir()
    rgb=np.zeros((30,30,3),dtype=np.uint8)
    depth=np.full((30,30),1.0,dtype=np.float32)
    Image.fromarray(rgb).save(p/'rgb.png')
    np.save(p/'depth.npy',depth)
    mask=np.zeros((30,30),dtype=np.uint8); mask[3:27,3:27]=255
    Image.fromarray(mask).save(p/'target_mask.png')
    (p/'camera.json').write_text(json.dumps({'depth_scale':1.0,'intrinsics':{'fx':30,'fy':30,'cx':14.5,'cy':14.5},'camera_to_world':np.eye(4).tolist(),'pose_source':'calibrated'}))
    frame=load_frame(p)
    result=analyse_view(frame,stride=1)
    assert result['object_frame'] is not None
    assert result['point_cloud_scope']=='target_mask'
