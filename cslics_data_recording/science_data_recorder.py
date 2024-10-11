#!/usr/bin/env Python3

# Author:   Alec Tutin
# Date:     2024-10-09

import struct
import json, logging, threading, time
from argparse import ArgumentParser
from cslics_mqtt import comms
from datetime import datetime
from logging import Logger
from paho.mqtt.client import Client as MQTTClient, MQTTMessage
from paho.mqtt.enums import CallbackAPIVersion
from pathlib import Path
from typing import List

SOFTWARE_NAME: str = 'cslics_science_data_recorder'
SOFTWARE_VERSION: str = 'v0.0'
SOFTWARE_TAG: str = f'{SOFTWARE_NAME} {SOFTWARE_VERSION}'

science_mode_ping_time: float = 60.0 * 15
timestamp_format: str = '%Y-%m-%d_%H-%M-%S'

class Options:
    __broker_host: str = 'localhost'
    __broker_port: int = 1883
    __config_path: Path
    __output_path: Path
    __pad_indices: int = 0

    def __init__(self):
        parser = ArgumentParser(SOFTWARE_TAG, description='CSLICS client handling science mode data recording')
        parser.add_argument('-b', '--broker-host', default=self.__broker_host, help='URI for the MQTT broker host')
        parser.add_argument('-p', '--broker-port', default=self.__broker_port, type=int, help='Port for the MQTT broker host')
        parser.add_argument('-c', '--config', required=True, metavar='/path/to/config.conf', help='Path to configuration file containing camera IDs to record data for')
        parser.add_argument('-o', '--output-directory', required=True, metavar='/path/to/output/', help='Directory to store the science mode data')
        parser.add_argument('--pad-indices', default=self.__pad_indices, type=int, help='Number of zeros to append to the start of index output')

        args = parser.parse_args()

        self.__broker_host = args.broker_host
        self.__broker_port = args.broker_port
        self.__config_path = Path(args.config)
        self.__output_path = Path(args.output_directory)
        self.__pad_indices = args.pad_indices

    @property
    def broker_host(self) -> str:
        return self.__broker_host
    
    @property
    def broker_port(self) -> int:
        return self.__broker_port
    
    @property
    def output_path(self) -> Path:
        return self.__output_path
    
    @property
    def config_path(self) -> Path:
        return self.__config_path
    
    @property
    def pad_indices(self) -> int:
        return self.__pad_indices


class CSLICSDataRecorder:
    def __init__(self, options: Options, logger: Logger):
        self.logger: Logger = logger.getChild(CSLICSDataRecorder.__name__)
        self.options: Options = options

        self.running: bool = True
        self.shutdown_event = threading.Event()

        self.camera_ids: List[str] = self.read_camera_uuids_from_conf()

        if len(self.camera_ids) == 0:
            raise Exception(f'No CSLICS camera UUIDs included in file: {self.options.config_path}')
        
        try:
            self.options.output_path.mkdir(parents = True, exist_ok = True)
        except:
            raise Exception(f'Unable to create directory at path: {self.options.output_path}')
        
        self.client = MQTTClient(CallbackAPIVersion.VERSION2, SOFTWARE_TAG)

        connected: bool = self.connect_to_mqtt()

        if not connected:
            raise Exception('Unable to establish connection to the MQTT broker!')
        
        self.__thread = threading.Thread(target=self.loop, name='science_mode_pinger')
        self.__thread.start()

    def read_camera_uuids_from_conf(self) -> List[str]:
        if not self.options.config_path.exists():
            raise Exception(f'Unable to find configuration file at path: {self.options.config_path}')
        
        with self.options.config_path.open() as config:
            lines: List[str] = config.readlines()

        result: List[str] = []
    
        for line in lines:
            line: str = line.strip()
            if len(line) == 0:
                continue

            result.append(line)
            
        return result

    def connect_to_mqtt(self) -> bool:
        self.logger.info(f'Connecting to MQTT broker at {self.options.broker_host}:{self.options.broker_port}')

        connected: bool = False
        
        while self.running and not connected:
            try:
                self.client.connect(self.options.broker_host, self.options.broker_port)
                connected = True
            except:
                time.sleep(1.0)
        
        if connected:
            self.subscribe_to_camera_topics()
            self.client.loop_start()
        
        return connected

    def shutdown(self) -> None:
        self.running = False
        self.shutdown_event.set()

    def subscribe_to_camera_topics(self) -> None:
        for uuid in self.camera_ids:
            topic_image: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_SCIENCE_DATA)
            
            self.client.subscribe(topic_image, qos=2)
            self.client.message_callback_add(topic_image, lambda client, user_data, message, camera_uuid=uuid: self.on_message_image(camera_uuid, message))

            topic_boxes: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_BOXES)

            self.client.subscribe(topic_boxes, qos=2)
            self.client.message_callback_add(topic_boxes, lambda client, user_data, message, camera_uuid=uuid: self.on_message_boxes(camera_uuid, message))

    def render_image_index(self, value: int) -> str:
        if self.options.pad_indices <= 0:
            return f'{value}'

        return f'{value}'.rjust(self.options.pad_indices, '0')

    def on_message_image(self, uuid: str, message: MQTTMessage) -> None:
        timestamp: datetime = datetime.now().strftime(timestamp_format)

        success, image_index, data = comms.try_parse_image_payload(message.payload)

        if not success:
            self.logger.error('Unable to unpack image!')
            return
        
        self.write_data_to_output_directory(uuid, data, f'{self.render_image_index(image_index)}_fullres_{timestamp}.jpg')

    @staticmethod
    def serialise_boxes_message(message: comms.BoxesMessage) -> bytes:
        detections: List[List[int | float]] = []

        for i in message.boxes:
            box: comms.Box = i

            detections.append([box.label, box.min_x, box.min_y, box.max_x, box.max_y])

        return json.dumps(detections).encode('utf-8')

    def on_message_boxes(self, uuid: str, message: MQTTMessage) -> None:
        timestamp: str = datetime.now().strftime(timestamp_format)

        boxes: comms.BoxesMessage = comms.BoxesMessage.from_buffer(message.payload)        
        
        self.write_data_to_output_directory(uuid, CSLICSDataRecorder.serialise_boxes_message(boxes), f'{self.render_image_index(boxes.image_index)}_boxes_{timestamp}.json')

    def write_data_to_output_directory(self, uuid: str, data: bytes, filename: str) -> None:
        directory: Path = self.options.output_path.joinpath(uuid)
        directory.mkdir(parents = True, exist_ok = True)

        path: Path = directory.joinpath(filename)

        self.logger.info(f'Storing data to: {path}')
        path.write_bytes(data)

    def loop(self) -> None:
        while self.running:
            for uuid in self.camera_ids:
                self.logger.info(f'Pinging camera: {uuid}...')
                self.client.publish(comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_SCIENCE), comms.pack_bool_message(True), retain=True)
            
            self.shutdown_event.wait(science_mode_ping_time)

        self.logger.info('Deactivating science mode and shutting down...')
        
        for uuid in self.camera_ids:
            self.client.publish(comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_SCIENCE), comms.pack_bool_message(False), retain=True)

        self.client.disconnect()

def main() -> None:
    logging.basicConfig(level=logging.DEBUG)
    logger: Logger = logging.getLogger(SOFTWARE_NAME)

    logger.info(f'Starting {SOFTWARE_TAG}')

    options = Options()
    
    monitor = CSLICSDataRecorder(options, logger)
    
    while True:
        try:
            input()
        except:
            print() #CTRL+D will not create a newline on the CLI
            break

    monitor.shutdown()


if __name__ == '__main__':
    main()
