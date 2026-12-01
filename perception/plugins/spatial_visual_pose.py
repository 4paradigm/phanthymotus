"""Fixed-scene RGB-D pose recovery using OpenCV ORB and PnP RANSAC."""

import cv2
import numpy as np


def solve_camera_pose(world, image, intrinsics):
    if len(world) < 24:
        return None
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        np.asarray(world, dtype=np.float64), np.asarray(image, dtype=np.float64),
        intrinsics, None, iterationsCount=80, reprojectionError=2.0,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < max(20, len(world) * .55):
        return None
    support = np.asarray(image)[inliers.ravel()]
    if np.min(np.ptp(support, axis=0)) < 45:
        return None
    world_to_camera = cv2.Rodrigues(rvec)[0]
    camera_to_world = world_to_camera.T
    return camera_to_world, -camera_to_world @ tvec.ravel()


class FixedScenePose:
    def __init__(self, calibration):
        rgb = calibration["rgb"]
        self.width, self.height = rgb["width"], rgb["height"]
        self.intrinsics = np.array([[rgb["fx"], 0, rgb["ppx"]],
                                    [0, rgb["fy"], rgb["ppy"]], [0, 0, 1]], dtype=float)
        self.detector = cv2.ORB_create(nfeatures=550)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reference = None
        self.initial_reference = None
        self.reference_pose = None

    def update(self, jpeg, detections, anchor_points, anchor_pose):
        small = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if small is None or small.shape != (self.height // 2, self.width // 2):
            return None
        # Decode directly at half resolution and keep correspondences in source pixels.
        mask = np.full(small.shape, 255, np.uint8)
        for detection in detections:
            box = detection.get("bbox")
            if (isinstance(box, list) and len(box) == 4
                    and all(isinstance(value, (int, float)) for value in box)
                    and np.isfinite(box).all()):
                x1, y1, x2, y2 = map(round, np.asarray(box) / 2)
                cv2.rectangle(mask, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), 0, -1)
        features, descriptors = self.detector.detectAndCompute(small, mask)
        if descriptors is None:
            return None
        pixels = np.asarray([feature.pt for feature in features]) * 2
        if self.reference is None:
            reference = self.make_reference(pixels, descriptors, anchor_points, anchor_pose)
            if reference is None:
                return None
            self.reference = self.initial_reference = reference
            self.reference_pose = anchor_pose
            return anchor_pose

        pose = self.match_reference(pixels, descriptors, self.reference)
        if pose is None and self.reference is not self.initial_reference:
            pose = self.match_reference(pixels, descriptors, self.initial_reference)
        if pose is not None and anchor_points is not None:
            _, old_rotation, old_offset = self.reference_pose
            _, rotation, offset = pose
            cosine = (np.trace(old_rotation.T @ rotation) - 1) / 2
            if cosine < np.cos(np.deg2rad(8)) or np.linalg.norm(offset - old_offset) > .2:
                # Anchor new image features using the solved pose in the existing world frame.
                reference = self.make_reference(pixels, descriptors, anchor_points, pose)
                if reference is not None:
                    self.reference = reference
                    self.reference_pose = pose
        return pose

    def make_reference(self, pixels, descriptors, depth, pose):
        points, projected = depth() if callable(depth) else depth
        scaled = np.rint(projected / 4).astype(int)
        width, height = self.width // 4 + 1, self.height // 4 + 1
        valid = ((scaled >= 0) & (scaled < [width, height])).all(axis=1)
        surface = np.full((height, width), np.inf)
        np.minimum.at(surface, (scaled[valid, 1], scaled[valid, 0]), points[valid, 2])
        kept, xyz = [], []
        for i, uv in enumerate(pixels):
            x, y = np.rint(uv / 4).astype(int)
            near = surface[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
            near = near[np.isfinite(near)]
            if len(near) >= 3 and np.ptp(near) <= .05:
                depth_z = float(np.median(near))
                px, py = (uv - self.intrinsics[:2, 2]) / self.intrinsics.diagonal()[:2]
                xyz.append([px * depth_z, py * depth_z, depth_z])
                kept.append(i)
        if len(kept) < 30:
            return None
        frame, rotation, offset = pose
        return frame, np.ascontiguousarray(descriptors[kept]), np.asarray(xyz) @ rotation.T + offset

    def match_reference(self, pixels, descriptors, reference):
        frame, reference_descriptors, world = reference
        world_matches, image_matches = [], []
        used = set()
        for pair in self.matcher.knnMatch(reference_descriptors, descriptors, k=2):
            if len(pair) != 2 or pair[0].distance >= .72 * pair[1].distance:
                continue
            match = pair[0]
            if match.trainIdx in used:
                continue
            used.add(match.trainIdx)
            world_matches.append(world[match.queryIdx])
            image_matches.append(pixels[match.trainIdx])
        result = solve_camera_pose(world_matches, image_matches, self.intrinsics)
        return (frame, *result) if result is not None else None
