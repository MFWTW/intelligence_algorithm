#!/usr/bin/env python3
"""Motion estimation and geometric checks for a short perpendicular retreat.

All poses and velocities are in odom; time is the mover cloud's ROS clock.
This module emits no commands. The executor owns cancellation and actuation.
"""
from collections import deque
from dataclasses import dataclass
import math


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def footprint_clusters(points, gap=0.08):
    """Connected components of the published 0.05 m footprint sampling grid."""
    cells = {}
    for point in points:
        if all(math.isfinite(v) for v in point):
            key = (math.floor(point[0] / gap), math.floor(point[1] / gap))
            cells.setdefault(key, []).append(tuple(point))
    groups = []
    while cells:
        key = next(iter(cells))
        pending = [cells[key].pop()]
        if not cells[key]:
            del cells[key]
        group = []
        while pending:
            x, y = pending.pop()
            group.append((x, y))
            ix, iy = math.floor(x / gap), math.floor(y / gap)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    key = ix + dx, iy + dy
                    nearby, rest = [], []
                    for p in cells.get(key, ()):
                        (nearby if math.dist(p, (x, y)) <= gap else rest).append(p)
                    pending.extend(nearby)
                    if rest:
                        cells[key] = rest
                    else:
                        cells.pop(key, None)
        # Discard fragments and merged boxes rather than guess their identity.
        if len(group) >= 3 and max(
                max(p[i] for p in group) - min(p[i] for p in group)
                for i in (0, 1)) <= 0.4:
            groups.append(tuple(group))
    return groups


@dataclass(frozen=True)
class Motion:
    identity: int
    x: float
    y: float
    vx: float
    vy: float
    stamp: float


class MotionTracker:
    """Associate footprint centroids and fit velocity over at least three frames."""

    def __init__(self):
        self.tracks = []
        self.next_id = 0
        self.last_stamp = None

    def update(self, points, pose, stamp):
        if not math.isfinite(stamp):
            return
        if self.last_stamp is not None and stamp < self.last_stamp:
            self.tracks.clear()
        elif stamp == self.last_stamp:
            return  # repeated policy ticks are not additional sensor frames
        self.last_stamp = stamp
        c, s = math.cos(pose[2]), math.sin(pose[2])
        centres = []
        for group in footprint_clusters(points):
            x = sum(p[0] for p in group) / len(group)
            y = sum(p[1] for p in group) / len(group)
            centres.append((pose[0] + c*x - s*y, pose[1] + s*x + c*y))
        self.tracks = [t for t in self.tracks if 0.0 <= stamp - t['stamp'] <= 0.35]
        used = set()
        for x, y in centres:
            options = [(math.hypot(x-t['x'], y-t['y']), i)
                       for i, t in enumerate(self.tracks) if i not in used
                       and math.hypot(x-t['x'], y-t['y']) <=
                       0.06 + 0.6 * (stamp-t['stamp'])]
            if options:
                _, index = min(options)
                track = self.tracks[index]
            else:
                track = {'identity': self.next_id, 'hist': deque(maxlen=12)}
                self.next_id += 1
                self.tracks.append(track)
                index = len(self.tracks) - 1
            used.add(index)
            track.update(x=x, y=y, stamp=stamp)
            track['hist'].append((stamp, x, y))
            while track['hist'] and stamp-track['hist'][0][0] > 0.6:
                track['hist'].popleft()

    def motion_at(self, point, now):
        live = [t for t in self.tracks if 0.0 <= now-t['stamp'] <= 0.35]
        if not live:
            return None
        track = min(live, key=lambda t: math.dist(point, (t['x'], t['y'])))
        if math.dist(point, (track['x'], track['y'])) > 0.22:
            return None
        hist = list(track['hist'])
        if len(hist) < 3 or hist[-1][0]-hist[0][0] < 0.2-1e-9:
            return None
        mean = [sum(p[i] for p in hist)/len(hist) for i in range(3)]
        denom = sum((p[0]-mean[0])**2 for p in hist)
        if denom <= 1e-9:
            return None
        vx, vy = [sum((p[0]-mean[0])*(p[i]-mean[i]) for p in hist)/denom
                  for i in (1, 2)]
        if not 0.05 <= math.hypot(vx, vy) <= 0.6:
            return None
        return Motion(track['identity'], track['x'], track['y'], vx, vy, track['stamp'])

    def by_id(self, identity, now):
        track = next((t for t in self.tracks if t['identity'] == identity), None)
        return self.motion_at((track['x'], track['y']), now) if track is not None else None


@dataclass(frozen=True)
class Plan:
    ux: float
    uy: float
    distance: float
    heading: float


def candidates(pose, motion, distance=0.4):
    """Both normal directions, preferring the one requiring less reverse alignment."""
    speed = math.hypot(motion.vx, motion.vy)
    if not math.isfinite(speed) or speed < 0.05 or not math.isfinite(distance) or distance <= 0.0:
        return []
    nx, ny = -motion.vy / speed, motion.vx / speed
    plans = [Plan(sign*nx, sign*ny, distance,
                  math.atan2(-sign*ny, -sign*nx)) for sign in (1, -1)]
    return sorted(plans, key=lambda p: abs(wrap(p.heading-pose[2])))


def samples(pose, plan, speed=0.12, turn_speed=0.5):
    """Ideal turn-then-reverse trajectory; checked again from each actual pose."""
    turn = wrap(plan.heading-pose[2])
    turn_time = abs(turn)/turn_speed
    # Include a settling/braking allowance before reversing.
    result = []
    n = max(1, math.ceil(turn_time/0.1))
    for i in range(n+1):
        fraction = i/n
        result.append((fraction*turn_time, pose[0], pose[1], pose[2]+fraction*turn))
    n = max(1, math.ceil(plan.distance/0.02))
    for i in range(n+1):
        distance = plan.distance*i/n
        result.append((turn_time+0.3+distance/speed,
                       pose[0]+plan.ux*distance, pose[1]+plan.uy*distance,
                       plan.heading))
    return result


def point_gap(point, pose, half_length=0.25, half_width=0.35):
    dx, dy = point[0]-pose[0], point[1]-pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    x, y = c*dx+s*dy, -s*dx+c*dy
    return math.hypot(max(0.0, abs(x)-half_length), max(0.0, abs(y)-half_width))


def dynamic_clear(trajectory, points, motion, min_gap=0.02, age=0.0, radius=0.43):
    """Predict the triggering box; other footprints must also remain outside the hull.

    Only the triggering box has a verified velocity here. Other footprints get
    a bounded-motion margin; every command is rechecked on a fresh cloud.
    """
    if not trajectory or not math.isfinite(radius) or radius <= 0:
        return False
    selected_points = [p for p in points if math.hypot(p[0]-motion.x, p[1]-motion.y) <= 0.22]
    if not selected_points:
        return False
    start = trajectory[0]
    age = max(0.0, age)
    initial = min(math.hypot(px+motion.vx*age-start[1], py+motion.vy*age-start[2])-radius
                  for px, py in selected_points)
    circle_gap = initial
    for t, x, y, yaw in trajectory:
        future = t + max(0.0, age)
        circle_gap = min(math.hypot(px+motion.vx*future-x, py+motion.vy*future-y)-radius
                         for px, py in selected_points)
        # At the requested late trigger the mover can already be inside the
        # recovery disk. Permit only an outward straight escape from that
        # existing overlap; never rotate an unverified carried envelope there.
        if initial < min_gap:
            if circle_gap < initial-0.002:
                return False
            if abs(wrap(yaw-start[3])) > 1e-3 and circle_gap <= min_gap+0.02*future:
                return False
        elif circle_gap <= min_gap+0.02*future:
            return False
        for px, py in points:
            selected = math.hypot(px-motion.x, py-motion.y) <= 0.22
            if selected:
                point = px+motion.vx*future, py+motion.vy*future
                margin = min_gap + 0.02*future
            else:
                point = px, py
                margin = min_gap + 0.6*future
                if math.hypot(px-x, py-y)-radius <= margin:
                    return False
            if point_gap(point, (x, y, yaw)) <= margin:
                return False
    return circle_gap > min_gap
