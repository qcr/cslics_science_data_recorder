#!/usr/bin/env Python3

# Author:   Alec Tutin
# Date:     2024-10-09

import logging, threading, time
from argparse import ArgumentParser
from cslics_mqtt import comms
from cslics_utilities import RendererNeuralResult
from cslics_utilities.capture_handler import CaptureHandler, CaptureResult, encode_boxes_message_as_json
from datetime import datetime
from logging import Logger
from paho.mqtt.client import Client as MQTTClient, MQTTMessage
from paho.mqtt.enums import CallbackAPIVersion
from pathlib import Path
from typing import List, Optional
from ultralytics import YOLO

SOFTWARE_NAME: str = 'cslics_science_data_recorder'
SOFTWARE_VERSION: str = 'v1.4'
SOFTWARE_TAG: str = f'{SOFTWARE_NAME} {SOFTWARE_VERSION}'

science_mode_ping_time: float = 60.0 * 15

folder_timestamp_format: str = '%Y-%m-%d'
file_timestamp_format: str = '%Y-%m-%d_%H-%M-%S'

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
        self.__logger: Logger = logger.getChild(CSLICSDataRecorder.__name__)
        self.__options: Options = options

        self.__running: bool = True
        self.__shutdown_event = threading.Event()

        self.__neural_renderers: dict[str, RendererNeuralResult] = self.__prepare_neural_renderers()

        self.__camera_ids: List[str] = self.__read_camera_uuids_from_conf()

        if len(self.__camera_ids) == 0:
            raise Exception(f'No CSLICS camera UUIDs included in file: {self.__options.config_path}')
        
        try:
            self.__options.output_path.mkdir(parents = True, exist_ok = True)
        except:
            raise Exception(f'Unable to create directory at path: {self.__options.output_path}')
        
        self.__client = MQTTClient(CallbackAPIVersion.VERSION2, SOFTWARE_TAG)

        connected: bool = self.__connect_to_mqtt()

        if not connected:
            raise Exception('Unable to establish connection to the MQTT broker!')
        
        self.__thread = threading.Thread(target=self.loop, name='science_mode_pinger')
        self.__thread.start()

    def __prepare_neural_renderers(self) -> dict[str, RendererNeuralResult]:
        renderers: dict[str, RendererNeuralResult] = {}

        for model_file in self.__options.models_path.glob('*.pt'):
            self.__logger.info(f'Preparing renderer for model: {model_file.stem}')
            model = YOLO(model_file.absolute())
            
            labels: List[str] = []

            for i in model.names:
                labels.append(model.names[i])

            renderers[model_file.stem] = RendererNeuralResult(labels, self.__logger)
        
        return renderers

    def __read_camera_uuids_from_conf(self) -> List[str]:
        if not self.__options.config_path.exists():
            raise Exception(f'Unable to find configuration file at path: {self.__options.config_path}')
        
        with self.__options.config_path.open() as config:
            lines: List[str] = config.readlines()

        result: List[str] = []
    
        for line in lines:
            line: str = line.strip()
            if len(line) == 0:
                continue

            result.append(line)
            
        return result

    def __connect_to_mqtt(self) -> bool:
        self.__logger.info(f'Connecting to MQTT broker at {self.__options.broker_host}:{self.__options.broker_port}')

        connected: bool = False
        
        while self.__running and not connected:
            try:
                self.__client.connect(self.__options.broker_host, self.__options.broker_port)
                connected = True
            except:
                time.sleep(1.0)
        
        if connected:
            self.__subscribe_to_camera_topics()
            self.__client.loop_start()
        
        return connected

    def __subscribe_to_camera_topics(self) -> None:
        for uuid in self.__camera_ids:
            capture_handler = CaptureHandler(self.__logger, on_capture_completed=lambda capture_result, uuid=uuid: self.__on_capture_completed(uuid, capture_result))

            topic_model: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_MODEL)

            self.__client.subscribe(topic_model, qos=2)
            self.__client.message_callback_add(topic_model, lambda client, user_data, message, uuid=uuid, capture_handler=capture_handler: self.__on_message_model(uuid, capture_handler, message))

            topic_image: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_SCIENCE_DATA)
            
            self.__client.subscribe(topic_image, qos=2)
            self.__client.message_callback_add(topic_image, lambda client, user_data, message, uuid=uuid, capture_handler=capture_handler: self.__on_message_image(uuid, capture_handler, message))

            topic_boxes: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_BOXES)

            self.__client.subscribe(topic_boxes, qos=2)
            self.__client.message_callback_add(topic_boxes, lambda client, user_data, message, uuid=uuid, capture_handler=capture_handler: self.__on_message_boxes(uuid, capture_handler, message))

    def __on_message_model(self, uuid: str, capture_handler: CaptureHandler, message: MQTTMessage) -> None:
        message: comms.ModelMessage = comms.ModelMessage.from_buffer(message.payload)

        renderer: Optional[RendererNeuralResult] = self.__neural_renderers.get(message.name)

        if renderer is None:
            self.__logger.error(f'{uuid}: Unable to fetch renderer for unknown model: {message.name}')

            return
        
        capture_handler.set_renderer(renderer)

    def __on_message_image(self, uuid: str, capture_handler: CaptureHandler, message: MQTTMessage) -> None:
        timestamp: datetime = datetime.now()

        if not capture_handler.has_renderer:
            self.__logger.warning(f'{uuid}: Unable to record data unless renderer is set!')
            return

        success, image_index, data = comms.try_parse_image_payload(message.payload)

        if not success:
            self.__logger.error('Unable to unpack image!')
            return
        
        capture_handler.set_image(timestamp, image_index, data)

    def __on_message_boxes(self, uuid: str, capture_handler: CaptureHandler, message: MQTTMessage) -> None:
        timestamp: str = datetime.now()

        if not capture_handler.has_renderer:
            self.__logger.warning(f'{uuid}: Unable to record data unless renderer is set!')

        boxes: comms.BoxesMessage = comms.BoxesMessage.from_buffer(message.payload)

        capture_handler.set_boxes(timestamp, boxes.image_index, boxes)

    def __on_capture_completed(self, uuid: str, capture_result: CaptureResult):
        # The path should be /path/to/output/<UUID>/<year-month-day>/<hour>/<filename>.<extension>

        timestamp: datetime = capture_result.timestamp

        date_string_folder: str = timestamp.strftime(folder_timestamp_format)
        date_string_file: str = timestamp.strftime(file_timestamp_format)

        directory: Path = self.__options.output_path.joinpath(uuid, date_string_folder, f'{timestamp.hour:02}')
        directory.mkdir(parents = True, exist_ok = True)

        self.__logger.info(f'Storing data to: {directory}/{date_string_file}_...')
        directory.joinpath(f'{date_string_file}_clean.jpg').write_bytes(capture_result.image_clean)
        directory.joinpath(f'{date_string_file}_rendered.jpg').write_bytes(capture_result.image_rendered)
        directory.joinpath(f'{date_string_file}_boxes.json').write_text(encode_boxes_message_as_json(capture_result.boxes), encoding='utf-8')

    def shutdown(self) -> None:
        self.__running = False
        self.__shutdown_event.set()

    def loop(self) -> None:
        while self.__running:
            for uuid in self.__camera_ids:
                self.__logger.info(f'Pinging camera: {uuid}...')
                self.__client.publish(comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_SCIENCE), comms.pack_bool_message(True), retain=True)
            
            self.__shutdown_event.wait(science_mode_ping_time)

        self.__logger.info('Deactivating science mode and shutting down...')
        
        for uuid in self.__camera_ids:
            self.__client.publish(comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_SCIENCE), comms.pack_bool_message(False), retain=True)

        self.__client.disconnect()


def main() -> None:
    logging.basicConfig()
    logger: Logger = logging.getLogger(SOFTWARE_NAME)
    logger.setLevel(logging.DEBUG)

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
