#!/usr/bin/python3
# -*- coding: utf-8 -*-

'''
*****************************************************************************************
*
*               ================================================
*                       Krishi coBot (KC) Theme (eYRC 2025-26)
*               ================================================
*
*  This script implements Task 1B - Bad Fruit Detection
*  
*  Team ID:          [ 1877 ]
*  Author List:      [ Sabir Bepari, Team 1877 ]
*  Filename:         task1b_boiler_plate.py
*  Functions:        colorimagecb, depthimagecb, bad_fruit_detection, process_image
*  Nodes:            fruits_tf
*                    Publishing Topics  - [ /tf ]
*                    Subscribing Topics - [ /camera/image_raw, /camera/depth/image_raw ]
*
*****************************************************************************************
'''

import sys
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from tf2_ros import TransformBroadcaster, Buffer, TransformListener
from geometry_msgs.msg import TransformStamped
import tf2_ros

# Runtime parameters
SHOW_IMAGE = True
DISABLE_MULTITHREADING = False

# ✅ Your team ID
TEAM_ID = "1877"

class FruitsTF(Node):
    """
    ROS2 Node for bad fruit detection and TF publishing.
    Detects grey/spoiled fruits using color filtering.
    """

    def __init__(self):
        super().__init__('fruits_tf')
        self.bridge = CvBridge()
        self.cv_image = None
        self.depth_image = None
        
        # TF setup
        self.tf_broadcaster = TransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Callback group handling
        if DISABLE_MULTITHREADING:
            self.cb_group = MutuallyExclusiveCallbackGroup()
        else:
            self.cb_group = ReentrantCallbackGroup()

        # Subscriptions
        self.create_subscription(Image, '/camera/image_raw', self.colorimagecb, 10, callback_group=self.cb_group)
        self.create_subscription(Image, '/camera/depth/image_raw', self.depthimagecb, 10, callback_group=self.cb_group)

        # Timer
        self.create_timer(0.2, self.process_image, callback_group=self.cb_group)

        if SHOW_IMAGE:
            cv2.namedWindow('fruits_tf_view', cv2.WINDOW_NORMAL)

        self.get_logger().info("✅ FruitsTF node started - Bad fruit detection active")
        self.get_logger().info(f"Team ID: {TEAM_ID}")

    def depthimagecb(self, data):
        try:
            self.depth_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'Error converting depth image: {e}')

    def colorimagecb(self, data):
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Error converting color image: {e}')

    def bad_fruit_detection(self, rgb_image):
        bad_fruits = []
        if rgb_image is None:
            return bad_fruits

        # Convert to HSV
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2HSV)
        hsv_blurred = cv2.GaussianBlur(hsv, (5, 5), 0)

        # **FIXED: Broader grey detection range**
        # Grey fruits have low saturation and mid-range brightness
        lower_grey = np.array([0, 0, 70])
        upper_grey = np.array([180, 70, 200])

        mask_grey = cv2.inRange(hsv_blurred, lower_grey, upper_grey)
        
        # **FIXED: Moderate morphological operations**
        kernel = np.ones((5, 5), np.uint8)
        mask_final = cv2.morphologyEx(mask_grey, cv2.MORPH_OPEN, kernel, iterations=2)
        mask_final = cv2.morphologyEx(mask_final, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(mask_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # **FIXED: Collect all valid fruit candidates**
        fruit_candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            # **FIXED: More lenient area thresholds**
            if area < 800 or area > 30000:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            
            # **FIXED: Relaxed aspect ratio for fruits**
            aspect_ratio = float(w) / h if h > 0 else 0
            if aspect_ratio < 0.5 or aspect_ratio > 2.0:
                continue

            # Calculate circularity
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # **FIXED: More lenient circularity for fruit shapes**
            if circularity < 0.3:
                continue

            cX = x + w // 2
            cY = y + h // 2

            # **FIXED: Get depth info**
            distance = 0.0
            if self.depth_image is not None and cY < self.depth_image.shape[0] and cX < self.depth_image.shape[1]:
                d = float(self.depth_image[cY, cX]) / 1000.0
                if d > 0 and d < 5.0:
                    distance = d

            if distance <= 0:
                continue

            # **FIXED: Region of interest - focus on table area (left side)**
            # Exclude conveyor belt and robot areas
            height, width = rgb_image.shape[:2]
            if cY < height * 0.3 or cY > height * 0.7:  # Skip top/bottom regions
                continue
            if cX > width * 0.6:  # Skip right side (robot area)
                continue

            fruit_candidates.append({
                'center': (cX, cY),
                'distance': distance,
                'width': w,
                'area': area,
                'contour': cnt,
                'circularity': circularity
            })

        # **FIXED: Filter based on region and sort by area**
        # Remove duplicates that are too close to each other
        filtered_fruits = []
        for fruit in fruit_candidates:
            is_duplicate = False
            for existing in filtered_fruits:
                cX1, cY1 = fruit['center']
                cX2, cY2 = existing['center']
                distance = np.sqrt((cX1 - cX2)**2 + (cY1 - cY2)**2)
                if distance < 50:  # If centers are too close, it's same fruit
                    is_duplicate = True
                    break
            if not is_duplicate:
                filtered_fruits.append(fruit)

        # **FIXED: Sort by area and take top 3**
        filtered_fruits.sort(key=lambda x: x['area'], reverse=True)
        bad_fruits_final = filtered_fruits[:3]

        # Draw detections
        fruit_id = 1
        for fruit in bad_fruits_final:
            cX, cY = fruit['center']
            x, y, w, h = cv2.boundingRect(fruit['contour'])
            
            cv2.rectangle(rgb_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(rgb_image, (cX, cY), 5, (0, 0, 255), -1)
            cv2.putText(rgb_image, f"bad_fruit_{fruit_id}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            fruit['id'] = fruit_id
            fruit_id += 1

        return bad_fruits_final

    def process_image(self):
        if self.cv_image is None or self.depth_image is None:
            return

        # Camera intrinsics
        sizeCamX = 1280
        sizeCamY = 720
        centerCamX = 640.0
        centerCamY = 360.0
        focalX = 915.0
        focalY = 915.0

        display_image = self.cv_image.copy()
        bad_fruits = self.bad_fruit_detection(display_image)

        for fruit in bad_fruits:
            cX, cY = fruit['center']
            distance = fruit['distance']
            fruit_id = fruit['id']

            x_3d = distance * (cX - centerCamX) / focalX
            y_3d = distance * (cY - centerCamY) / focalY
            z_3d = distance

            # Publish TF camera_link → cam_<id>
            t_cam = TransformStamped()
            t_cam.header.stamp = self.get_clock().now().to_msg()
            t_cam.header.frame_id = 'camera_link'
            t_cam.child_frame_id = f'cam_{fruit_id}'
            t_cam.transform.translation.x = x_3d
            t_cam.transform.translation.y = y_3d
            t_cam.transform.translation.z = z_3d
            t_cam.transform.rotation.w = 1.0
            self.tf_broadcaster.sendTransform(t_cam)

            # Publish TF base_link → 1877_bad_fruit_<id>
            t_base = TransformStamped()
            t_base.header.stamp = self.get_clock().now().to_msg()
            t_base.header.frame_id = 'base_link'
            t_base.child_frame_id = f'{TEAM_ID}_bad_fruit_{fruit_id}'
            t_base.transform.translation.x = x_3d
            t_base.transform.translation.y = y_3d
            t_base.transform.translation.z = z_3d
            t_base.transform.rotation.w = 1.0
            self.tf_broadcaster.sendTransform(t_base)

            self.get_logger().info(f"Published TF for {TEAM_ID}_bad_fruit_{fruit_id}")

        if SHOW_IMAGE:
            cv2.imshow('fruits_tf_view', display_image)
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = FruitsTF()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info("Shutting down FruitsTF")
        node.destroy_node()
        rclpy.shutdown()
        if SHOW_IMAGE:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()