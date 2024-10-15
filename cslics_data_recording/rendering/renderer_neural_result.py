#!/usr/bin/env python3

# Author:   Alec Tutin
# Date:     2024-06-17

import cv2, colorsys
from typing import List
from logging import Logger
from datetime import datetime
from numpy import ndarray
from cslics_mqtt.comms import Box

class RendererNeuralResult:
    def __init__(self, labels: List[str], logger: Logger):
        self.logger: Logger = logger.getChild(RendererNeuralResult.__name__)
        self.labels: List[str] = labels
        self.font: int = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale: float = 5.0
        self.font_thickness: int = 4
        text_size, _ = cv2.getTextSize('I', self.font, self.font_scale, self.font_thickness)
        self.font_height: int = text_size[1]

    def get_label_colour(self, label: int) -> cv2.typing.Scalar:
        label_count: int = len(self.labels)
        label_t: float = label / label_count
        rgb = colorsys.hsv_to_rgb(label_t, 0.8, 1.0)
        return (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))

    def draw_labels(self, mat: ndarray, counts: List[int]) -> None:
        height, _, _ = mat.shape

        if len(self.labels) != len(counts):
            self.logger.warning(f'Number of counts ({len(counts)}) does not match model labels ({len(self.labels)})!')

        for i in range(len(self.labels)):
            label: str = self.labels[i]

            origin: cv2.typing.Point = (10, height - 40 - i * (self.font_height + 5))
            colour: cv2.typing.Scalar = self.get_label_colour(i)

            count: int = counts[i] if len(counts) > i else 0

            cv2.putText(mat, f'{label} - {count}', origin, self.font, self.font_scale, colour, self.font_thickness)
    
    def draw_boxes(self, mat: ndarray, boxes: List[Box]) -> None:
        height, width, _ = mat.shape

        if width == 0 or height == 0:
            return
        
        for box in boxes:
            bl = (int(box.min_x * width), int(box.min_y * height))
            tr = (int(box.max_x * width), int(box.max_y * height))

            cv2.rectangle(mat, bl, tr, self.get_label_colour(box.label), 4)
    
    def draw_timestamp(self, mat: ndarray, timestamp: datetime) -> None:
        height, width, _ = mat.shape

        if width == 0 or height == 0:
            return
        
        timestamp_string: str = timestamp.strftime('%Y-%m-%d %H:%M:%S')
        text_size, _ = cv2.getTextSize(timestamp_string, self.font, self.font_scale, self.font_thickness)
        origin: cv2.typing.Point = (width - text_size[0] - 10, height - 40)
        colour: cv2.typing.Scalar = (255, 255, 255)
        cv2.putText(mat, timestamp_string, origin, self.font, self.font_scale, colour, self.font_thickness)
