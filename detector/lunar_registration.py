# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
"""Exposure-stable translation of a manually validated lunar disk.

Under severe saturation, absolute limb threshold positions can move when the
camera gain/exposure changes. Register successive images of the *same camera
setting* instead. A new exposure/gain starts a new reference frame at the
trusted center, preventing brightness-induced apparent motion from dragging
an operator-approved circle across the ROI.

This is center-only tracking: the radius and terminator are never refitted.
"""
from __future__ import annotations

import math
import cv2
import numpy as np


class LunarTranslationTracker:
    def __init__(self, max_side=640):
        self.max_side = int(max_side)
        self.calibration_mode = False
        self.reset()

    def reset(self):
        self.reference = None
        self.reference_circle = None
        self.reference_roi = None
        self.reference_time = None
        self.accepted = 0
        self.last_position = None
        # Hold only the most recent successfully registered camera frame.
        # A verified calibration movement can rebase the image reference at
        # the new *physical* lunar position, preventing cumulative drift from
        # exceeding the registration search band after several mount pulses.
        self.last_measured_frame = None
        self.last_measured_roi = None

    def set_calibration_mode(self, enabled):
        self.calibration_mode = bool(enabled)

    def rebase_after_verified_pulse(self, approved_center, radius):
        """Recenter the reference after the GUI verifies a calibration pulse.

        Unlike blindly resetting, this uses the ACTUAL independently accepted
        post-pulse image and the approved center, preserving a reference ready
        for the NEXT calibration pulse. An unconfirmed frame never rebases.
        """
        if self.last_measured_frame is None or self.last_measured_roi is None:
            return False
        center = tuple(map(float, approved_center))
        if (self.last_position is None or
                math.dist(center, self.last_position) > max(5., .018*radius)):
            return False
        circle = (center[0], center[1], float(radius))
        new_features = self._features(self.last_measured_frame, circle)
        if new_features is None:
            return False
        self.reference, self.scale = new_features
        self.reference_circle = circle
        self.reference_roi = self.last_measured_roi
        self.last_position = center
        self.accepted = 0
        self.last_measured_frame = None
        self.last_measured_roi = None
        return True

    def seed_from_confirmed_frame(self, frame, circle, roi, timestamp):
        """Start a fresh registration reference after independent limb recovery.

        This is used only when the MoonDetectionThread has already confirmed a
        wider-area bright/dark-limb center on multiple frames. It never promotes
        a single unverified or manually guessed circle to a camera measurement.
        """
        if frame is None or frame.ndim != 2 or frame.size == 0:
            return False
        circle = tuple(map(float, circle))
        roi = tuple(roi)
        if (not all(math.isfinite(v) for v in circle) or circle[2] < 25 or
                self._illumination_arc(frame, circle) < .33):
            return False
        features = self._features(frame, circle)
        if features is None:
            return False
        self.reference, self.scale = features
        self.reference_circle = circle
        self.reference_roi = roi
        self.reference_time = float(timestamp)
        self.last_position = circle[:2]
        self.last_measured_frame = frame
        self.last_measured_roi = roi
        self.accepted = 0
        return True

    @staticmethod
    def _illumination_arc(frame, circle):
        """Check that an actual illuminated outer arc exists near this disk.

        Uses multiple pixels around the physical limb, not the displayed red
        overlay or the absolute position of an overexposed threshold contour.
        """
        h, w = frame.shape
        cx, cy, r = map(float, circle)
        if r < 28:
            return 0.0
        stride = max(1, int(max(frame.shape)/450))
        sample = frame[::stride, ::stride]
        s = 1.0/stride
        cx,cy,r=cx*s,cy*s,r*s
        ys,xs=np.where(sample >= 235)
        if len(xs)<max(50,int(.001*sample.size)):
            return 0.0
        angle=math.atan2(float(ys.mean())-cy,float(xs.mean())-cx)
        th=angle+np.linspace(-1.05,1.05,85,dtype=np.float32)
        gap=max(2.0,min(9.0,.027*r))
        # Tolerance accounts for variable PSF halo around a saturated edge.
        offsets=[-max(3.0,.030*r),0,max(3.0,.030*r)]
        xx=np.cos(th);yy=np.sin(th)
        smooth=cv2.GaussianBlur(sample,(5,5),1.0).astype(np.float32)
        strongest=np.zeros(th.shape,np.float32)
        for offset in offsets:
            xi=np.rint(cx+(r+offset-gap)*xx).astype(int)
            yi=np.rint(cy+(r+offset-gap)*yy).astype(int)
            xo=np.rint(cx+(r+offset+gap)*xx).astype(int)
            yo=np.rint(cy+(r+offset+gap)*yy).astype(int)
            good=(xi>=1)&(xo>=1)&(yi>=1)&(yo>=1)&(xi<sample.shape[1]-1)&(xo<sample.shape[1]-1)&(yi<sample.shape[0]-1)&(yo<sample.shape[0]-1)
            d=np.zeros(th.shape,np.float32)
            d[good]=smooth[yi[good],xi[good]]-smooth[yo[good],xo[good]]
            strongest=np.maximum(strongest,d)
        # Support must cover a long bright arc, not just a few hot pixels.
        supporting=strongest>max(7.0,0.05*float(np.percentile(strongest,95)))
        if supporting.sum()<25:
            return 0.0
        n=int(supporting.sum())
        span=(int(np.flatnonzero(supporting)[-1])-int(np.flatnonzero(supporting)[0]))/len(th)
        if span<.50:
            return 0.0
        return float(n/len(th))

    def _features(self, frame, circle):
        h,w=frame.shape
        scale=min(1.0, float(self.max_side)/max(h,w))
        if scale<1.0:
            image=cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        else:
            image=frame
        image=cv2.GaussianBlur(image,(5,5),1.0)
        # High-gradient outer limb exists even when the illuminated interior is
        # completely clipped. Ignore the disk's crater texture and terminator.
        gx=cv2.Sobel(image,cv2.CV_32F,1,0,ksize=3)
        gy=cv2.Sobel(image,cv2.CV_32F,0,1,ksize=3)
        gradient=cv2.magnitude(gx,gy)
        cx,cy,r=(float(v)*scale for v in circle)
        yy,xx=np.ogrid[:image.shape[0],:image.shape[1]]
        distance=np.sqrt((xx-cx)**2+(yy-cy)**2)
        # A wide annulus (.83..1.16r) includes strong *internal* terminator
        # gradients. Under changes in saturation they can dominate the true
        # outer rim and cause a false whole-frame translation. Constrain the
        # correlation to the neighborhood of the approved physical limb.
        band=(distance>=.89*r)&(distance<=1.11*r)
        # A fixed reference-coordinate mask is used for BOTH frames; the mask
        # must not move with each candidate or invent spurious translations.
        values=gradient[band]
        if values.size<50:
            return None
        threshold=max(5.0,float(np.percentile(values,75)))
        gradient=np.clip(gradient,0,threshold*4)
        gradient[~band]=0
        gradient=np.ascontiguousarray(gradient,dtype=np.float32)
        return gradient,scale

    def verify_rim(self, frame, circle):
        """Fresh rim-support check independent of phase-correlation scoring.

        The frame-to-frame registration alone says only how the image moved;
        the extra check ensures that a long saturated outer lunar rim is still
        present at the chosen center. GUI guiding additionally requires two
        verified camera frames and validates every mount-pulse response.
        """
        if frame is None or self.last_position is None:
            return False
        cx, cy, radius = map(float, circle)
        if math.hypot(cx-self.last_position[0],cy-self.last_position[1]) > max(6.0,0.018*radius):
            return False
        return self._illumination_arc(frame, circle) >= 0.33

    def measure(self, frame, circle, roi, timestamp):
        """Return (x, y, quality, fresh) or None.

        First post-change image seeds a new reference; *does not* certify the
        reference center or provide a mount-guiding measurement. Subsequent
        frames must provide good relative-registration evidence.
        """
        if frame is None or frame.ndim!=2:
            return None
        circle=tuple(map(float,circle))
        roi=tuple(roi)
        support=self._illumination_arc(frame,circle)
        if support<.33:
            return None
        if self.reference is None or self.reference_roi!=roi:
            feat=self._features(frame,circle)
            if feat is None:
                return None
            self.reference,self.scale=feat
            self.reference_circle=circle
            self.reference_roi=roi
            self.reference_time=float(timestamp)
            self.last_position=None
            self.accepted=0
            return None
        features=self._features(frame,self.reference_circle)
        if features is None or features[0].shape!=self.reference.shape:
            self.reset();return None
        current=features[0]
        (dx,dy),response=cv2.phaseCorrelate(self.reference,current)
        if not np.isfinite((dx,dy,response)).all() or response<0.16:
            return None
        # The scene cannot jump this far without triggering a separate recovery.
        shift=math.hypot(dx,dy)/self.scale
        r=circle[2]
        # Normal monitoring forbids large jumps. During mount calibration the
        # telescope deliberately moves between successive 2 Hz frames, so
        # permit a larger *candidate* displacement; the center guard still
        # requires repeat measurements, and the GUI independently caps each
        # pulse's observed motion before accepting its result.
        permitted = (max(50.0, min(0.18*r, 130.0)) if self.calibration_mode
                     else max(24.0, 0.075*r))
        if shift > permitted:
            return None
        cx=self.reference_circle[0]+dx/self.scale
        cy=self.reference_circle[1]+dy/self.scale
        if not(0<=cx<frame.shape[1] and 0<=cy<frame.shape[0]):
            return None
        # A correlation peak alone is insufficient: check that the current
        # camera frame independently contains a broad outer lunar rim at the
        # *proposed* center as well as the old center.  Never accept a shifted
        # mask matching a bright terminator without rim support.
        if self._illumination_arc(frame,(cx,cy,r)) < .33:
            return None
        self.accepted+=1
        self.last_position=(cx,cy)
        self.last_measured_frame = frame
        self.last_measured_roi = roi
        return float(cx),float(cy),float(response),True
