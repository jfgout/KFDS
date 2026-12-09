# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""v3.14 regression: global manual line push, physical fit, cleanup after failure."""
import ast
import pathlib
from types import SimpleNamespace
import numpy as np
from boundary_tools import infer_dark_normal, shift_curve
from moon_detection import validate_search_boundary
from phase_geometry import phase_model_curve, _refine_phase_boundary_locally


def _sample_image_setup():
    width,height=440,410
    cx,cy,r=220.,205.,145.
    xx=np.linspace(-r,r,181)
    yy=cy-0.16*r*np.sqrt(np.maximum(0,1-(xx/r)**2))
    curve=np.column_stack((cx+xx,yy))
    Y,X=np.mgrid[:height,:width]
    inside=(X-cx)**2+(Y-cy)**2 <= r*r
    split=cy-0.16*r*np.sqrt(np.maximum(0,1-((X-cx)/r)**2))
    image=np.where(inside & (Y>split),200, np.where(inside,30,0)).astype('uint8')
    return image,(cx,cy,r),curve


def test_direction_follows_actual_dark_half_not_curve_sign():
    img,circle,curve=_sample_image_setup()
    n=infer_dark_normal(circle,curve,lambda x,y:int(img[y,x]),img.shape)
    assert n is not None
    assert n[1] < -.98  # Dark hemisphere is above curve.
    shifted=shift_curve(circle,curve,n,.05)
    assert shifted is not None
    assert validate_search_boundary(circle,shifted)
    assert shifted[len(shifted)//2,1]<curve[len(curve)//2,1]-.045*circle[2]
    assert np.array_equal(shifted[0],curve[0])
    assert np.array_equal(shifted[-1],curve[-1])
    reverse=shift_curve(circle,shifted,n,-.05)
    assert reverse is not None
    assert np.max(np.abs(reverse-curve))<1e-7


def test_no_assumed_side_for_blank_frame_and_reject_excessive_edit():
    img,circle,curve=_sample_image_setup()
    blank=np.zeros_like(img)
    n=infer_dark_normal(circle,curve,lambda x,y:int(blank[y,x]),blank.shape)
    assert n is None
    assert shift_curve(circle,curve,[0,-1],.5) is None
    assert shift_curve(circle,curve,[0,0],.05) is None


def test_local_refiner_tracks_a_small_global_real_edge_shift():
    # Artificial lunar terminator with a +3% radius offset toward the bright
    # hemisphere (down).  This is a fit test, not a radiometric simulation.
    h,w=480,480
    cx,cy,r=240.,240.,160.
    f=.72
    a=np.pi/2
    n=np.array([0.,1.]);t=np.array([-1.,0.])
    Y,X=np.mgrid[:h,:w]
    u=(Y-cy)*n[1]+(X-cx)*n[0]
    v=(Y-cy)*t[1]+(X-cx)*t[0]
    threshold=(1-2*f)*r*np.sqrt(np.maximum(0,1-(v/r)**2)) + .027*r
    inside=(X-cx)**2+(Y-cy)**2 < r*r
    im=np.where(inside & (u>threshold), 185, np.where(inside,22,0)).astype('uint8')
    physical=phase_model_curve((cx,cy,r),a,f,0.)
    d=_refine_phase_boundary_locally(im,(cx,cy,r),a,physical)
    assert d is not None
    assert .007*r<np.median(d[len(d)//3:2*len(d)//3])<.05*r


class _Control:
    def __init__(self,checked=False):
        self.enabled=False
        self._checked=checked
    def setEnabled(self,v):self.enabled=bool(v)
    def isChecked(self):return self._checked
    def setChecked(self,v):self._checked=bool(v)


def _load_cleanup_method():
    path=pathlib.Path(__file__).resolve().parents[1]/'lunar_viewer.py'
    tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MainWindow')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_auto_geom_end')
    # Source-only method test: CI does not require the PySide6 or ZWO SDK.
    code=compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec')
    ns={}
    exec(code,ns)
    return ns['_auto_geom_end']


def test_auto_geometry_failure_restores_roi_without_high_speed_support_attr():
    cleanup=_load_cleanup_method()
    obj=SimpleNamespace()
    names=('select_roi_button','reset_roi_button','auto_geom_start','auto_geom_cancel',
           'auto_geom_accept','exp_slider','gain_slider','detect_checkbox','format_combo',
           'bin_combo','calibrate_button','lock_button','manual_panel','high_speed_checkbox',
           'geometry_lock')
    for name in names:setattr(obj,name,_Control(checked=name=='detect_checkbox'))
    obj.select_roi_button.enabled=False
    obj.reset_roi_button.enabled=False
    obj.auto_geom_token=1
    obj.auto_geom_ready=True
    obj.auto_geom={'phase':'sweep'}
    obj.auto_geom_probe_busy=True
    obj.ekos=None
    obj.latest_image=None
    obj.detector=SimpleNamespace(set_enabled=lambda v:None)
    obj.camera_thread=SimpleNamespace(set_geometry_capture=lambda v:None,
                  change_exposure=lambda v:None,change_gain=lambda v:None)
    obj._auto_geom_display_settings=lambda e,g:None
    # Deliberately NO high_speed_supported attribute: this reproduced the user's
    # AttributeError after both success and failure in v3.13.
    cleanup(obj,restore_settings=True,initial={'exposure_us':20000,'gain':120})
    assert obj.select_roi_button.enabled and obj.reset_roi_button.enabled
    assert obj.auto_geom is None and not obj.auto_geom_probe_busy
    assert not obj.high_speed_checkbox.enabled


def test_cleanup_acceptance_also_restores_roi():
    cleanup=_load_cleanup_method()
    obj=SimpleNamespace()
    names=('select_roi_button','reset_roi_button','auto_geom_start','auto_geom_cancel',
           'auto_geom_accept','exp_slider','gain_slider','detect_checkbox','format_combo',
           'bin_combo','calibrate_button','lock_button','manual_panel','high_speed_checkbox',
           'geometry_lock')
    for name in names:setattr(obj,name,_Control(checked=name=='detect_checkbox'))
    obj.auto_geom_token=2;obj.auto_geom={'phase':'proposed'}
    obj.auto_geom_probe_busy=True;obj.auto_geom_ready=True
    obj.high_speed_supported=True
    obj.latest_image=None;obj.ekos=None
    obj.detector=SimpleNamespace(set_enabled=lambda v:None)
    obj.camera_thread=SimpleNamespace(set_geometry_capture=lambda v:None)
    cleanup(obj,restore_settings=False)
    assert obj.select_roi_button.enabled and obj.reset_roi_button.enabled
    assert obj.high_speed_checkbox.enabled


def test_worker_push_changes_locked_search_curve_not_circle():
    import threading
    path=pathlib.Path(__file__).resolve().parents[1]/'lunar_viewer.py'
    tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MoonDetectionThread')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='push_locked_boundary')
    ns={'np':np,'shift_curve':shift_curve,'validate_search_boundary':validate_search_boundary}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    worker=SimpleNamespace()
    worker.lock=threading.Lock()
    img,circle,curve=_sample_image_setup()
    cx,cy,r=circle
    worker.locked_geometry={
        'circle':circle,
        'terminator_offsets':curve-np.array([cx,cy]),
        'radius':r,
        'provisional':False,
    }
    worker.locked_center_absolute=(cx+20,cy+30)
    original=worker.locked_geometry['terminator_offsets'].copy()
    assert ns['push_locked_boundary'](worker,.025,[0,-1])
    assert worker.locked_geometry['radius']==r
    assert worker.locked_center_absolute==(cx+20,cy+30)
    assert not np.array_equal(worker.locked_geometry['terminator_offsets'],original)
    assert validate_search_boundary((0,0,r),worker.locked_geometry['terminator_offsets'])
