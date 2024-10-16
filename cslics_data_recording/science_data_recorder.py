#!/usr/bin/env Python3

# Author:   Alec Tutin
# Date:     2024-10-09

import logging, threading, time
from argparse import ArgumentParser
from cslics_mqtt import comms
from cslics_utilities import CaptureHandler, RendererNeuralResult
from datetime import datetime
from logging import Logger
from paho.mqtt.client import Client as MQTTClient, MQTTMessage
from paho.mqtt.enums import CallbackAPIVersion
from pathlib import Path
from typing import List, Optional
from ultralytics import YOLO

SOFTWARE_NAME: str = 'cslics_science_data_recorder'
SOFTWARE_VERSION: str = 'v1.1'
SOFTWARE_TAG: str = f'{SOFTWARE_NAME} {SOFTWARE_VERSION}'

science_mode_ping_time: float = 60.0 * 15

class Options:
    __broker_host: str = 'localhost'
    __broker_port: int = 1883
    __config_path: Path
    __models_path: Path
    __output_path: Path

    def __init__(self):
        parser = ArgumentParser(SOFTWARE_TAG, description='CSLICS client handling science mode data recording')
        parser.add_argument('-b', '--broker-host', default=self.__broker_host, help='URI for the MQTT broker host')
        parser.add_argument('-p', '--broker-port', default=self.__broker_port, type=int, help='Port for the MQTT broker host')
        parser.add_argument('-c', '--config', required=True, metavar='/path/to/config.conf', help='Path to configuration file containing camera IDs to record data for')
        parser.add_argument('-m', '--model-directory', required=True, metavar='/path/to/model/files', help='Path to the directory containing the model files used for the CSLICS system')
        parser.add_argument('-o', '--output-directory', required=True, metavar='/path/to/output/', help='Directory to store the science mode data')

        args = parser.parse_args()

        self.__broker_host = args.broker_host
        self.__broker_port = args.broker_port
        self.__config_path = Path(args.config)
        self.__models_path = Path(args.model_directory)
        self.__output_path = Path(args.output_directory)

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
    def models_path(self) -> Path:
        return self.__models_path
    
    @property
    def config_path(self) -> Path:
        return self.__config_path


class CSLICSDataRecorder:
    def __init__(self, options: Options, logger: Logger):
        self.logger: Logger = logger.getChild(CSLICSDataRecorder.__name__)
        self.options: Options = options

        self.running: bool = True
        self.shutdown_event = threading.Event()

        self.neural_renderers: dict[str, RendererNeuralResult] = self.prepare_neural_renderers()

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

    def prepare_neural_renderers(self) -> dict[str, RendererNeuralResult]:
        renderers: dict[str, RendererNeuralResult] = {}

        for model_file in self.options.models_path.glob('*.pt'):
            self.logger.info(f'Preparing renderer for model: {model_file.stem}')
            model = YOLO(model_file.absolute())
            
            labels: List[str] = []

            for i in model.names:
                labels.append(model.names[i])

            renderers[model_file.stem] = RendererNeuralResult(labels, self.logger)
        
        return renderers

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
            capture_handler = CaptureHandler(uuid, self.options.output_path, self.logger)

            topic_model: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_MODEL)

            self.client.subscribe(topic_model, qos=2)
            self.client.message_callback_add(topic_model, lambda client, user_data, message, capture_handler=capture_handler: self.on_message_model(capture_handler, message))

            topic_image: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_SCIENCE_DATA)
            
            self.client.subscribe(topic_image, qos=2)
            self.client.message_callback_add(topic_image, lambda client, user_data, message, capture_handler=capture_handler: self.on_message_image(capture_handler, message))

            topic_boxes: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_BOXES)

            self.client.subscribe(topic_boxes, qos=2)
            self.client.message_callback_add(topic_boxes, lambda client, user_data, message, capture_handler=capture_handler: self.on_message_boxes(capture_handler, message))

    def on_message_model(self, capture_handler: CaptureHandler, message: MQTTMessage) -> None:
        message: comms.ModelMessage = comms.ModelMessage.from_buffer(message.payload)

        renderer: Optional[RendererNeuralResult] = self.neural_renderers.get(message.name)

        if renderer is None:
            raise Exception(f'Unable to fetch renderer for unknown model: {message.name}')
        
        capture_handler.set_renderer(renderer)

    def on_message_image(self, capture_handler: CaptureHandler, message: MQTTMessage) -> None:
        timestamp: datetime = datetime.now()

        success, image_index, data = comms.try_parse_image_payload(message.payload)

        if not success:
            self.logger.error('Unable to unpack image!')
            return
        
        capture_handler.set_image(timestamp, image_index, data)

    def on_message_boxes(self, capture_handler: CaptureHandler, message: MQTTMessage) -> None:
        timestamp: str = datetime.now()

        boxes: comms.BoxesMessage = comms.BoxesMessage.from_buffer(message.payload)

        capture_handler.set_boxes(timestamp, boxes.image_index, boxes)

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
