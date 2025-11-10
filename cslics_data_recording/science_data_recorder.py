#!/usr/bin/env Python3

# Public licence for commercial/non-commercial use RRA (internationally)
# 
# Each Project IP Owner grants to, or must obtain for, each other Party and any member of the public a perpetual, irrevocable, worldwide, non-exclusive, royalty-free, non-transferable licence (including a right of sub-license to any person (in the case of GBRF including, but not limited to, the Department)) to Use the Project IP and Project Improvements, in the field of reef restoration and adaptation, for:
# 
#   (a) non-commercial purposes, educational and/or research purposes (including for the performance of Core Commonwealth Functions by the Department); and/or
#   (b) commercial purposes, whether in Australia or elsewhere.
# 
# Each Project IP Owner acknowledges that any licence granted to the Department for Core Commonwealth Functions will not be restricted to use in the field of reef restoration and adaptation.
# 
# Derivative works must be distributed with a copy of this licence which does not further restrict the rights of licensees.
# 
# Amendment providing additional Limitation of Liability for QUT
# 
# QUT does not warrant that:
# 
#   (a) software/code is fit for the Approved Purpose, or that it has any particular qualities or characteristics;
#   (b) the software/code is free from errors, viruses, worms, or similar defects;
#   (c) the use of the software/code by the Licensee will lead to any particular result; or
#   (d) the use of the software/code will not infringe the rights (including Intellectual Property rights) of any person.
# 
# Copyright (C) 2025 Queensland University of Technology
# 

# Author:   Alec Tutin
# Date:     2024-10-09

import logging, random, threading
from argparse import ArgumentParser
from cslics_mqtt import comms
from cslics_utilities import RendererNeuralResult
from cslics_utilities.capture_handler import CaptureHandler, CaptureResult, encode_boxes_as_json
from datetime import datetime, timedelta
from logging import Logger
from paho.mqtt.client import Client as MQTTClient, MQTTMessage
from paho.mqtt.enums import CallbackAPIVersion
from pathlib import Path
from typing import List, Optional
from threading import Event, Thread
from ultralytics import YOLO

SOFTWARE_NAME: str = 'cslics_science_data_recorder'
SOFTWARE_VERSION: str = 'v1.8'
SOFTWARE_TAG: str = f'{SOFTWARE_NAME} {SOFTWARE_VERSION}'

science_mode_ping_time: float = 60.0 * 15

folder_timestamp_format: str = '%Y-%m-%d'
file_timestamp_format: str = '%Y-%m-%d_%H-%M-%S+%f'

class Options:
    """A class for handling parameters for the `CSLICSDataRecorder`."""

    def __init__(self):
        self.__broker_host: str = 'localhost'
        self.__broker_port: int = 1883

        self.__max_frequency: Optional[int] = None
        self.__skip_render: bool = False

        parser = ArgumentParser(SOFTWARE_TAG, description='CSLICS client handling science mode data recording')
        parser.add_argument('-b', '--broker-host', default=self.__broker_host, help='URI for the MQTT broker host')
        parser.add_argument('-p', '--broker-port', type=int, default=self.__broker_port, help='Port for the MQTT broker host')
        parser.add_argument('-c', '--config', required=True, metavar='/path/to/config.conf', help='Path to configuration file containing camera IDs to record data for')
        parser.add_argument('-m', '--model-directory', required=True, metavar='/path/to/model/files', help='Path to the directory containing the model files used for the CSLICS system')
        parser.add_argument('-o', '--output-directory', required=True, metavar='/path/to/output/', help='Directory to store the science mode data')
        parser.add_argument('-f', '--max-frequency', type=int, default=self.__max_frequency, help='Maxmimum number of images to record per camera per hour')
        parser.add_argument('--skip-render', action='store_true', default=self.__skip_render, help='Whether to skip generation and storage of rendered images')

        args = parser.parse_args()

        self.__broker_host = args.broker_host
        self.__broker_port = args.broker_port
        self.__config_path: Path = Path(args.config)
        self.__models_path: Path = Path(args.model_directory)
        self.__output_path: Path = Path(args.output_directory)
        self.__max_frequency = args.max_frequency
        self.__skip_render = args.skip_render

    @property
    def broker_host(self) -> str:
        """The URI for the MQTT broker host."""
        return self.__broker_host
    
    @property
    def broker_port(self) -> int:
        """The port for the MQTT broker host."""
        return self.__broker_port
    
    @property
    def output_path(self) -> Path:
        """The base path for the data recorder to save output to."""
        return self.__output_path
    
    @property
    def models_path(self) -> Path:
        """The path containing all the models used by the CSLICS system."""
        return self.__models_path
    
    @property
    def config_path(self) -> Path:
        """The path to the CSLICS Science Data Recorder configuration file."""
        return self.__config_path
    
    @property
    def max_frequency(self) -> int:
        """The maxmimum number of images to record per camera per hour."""
        return self.__max_frequency
    
    @property
    def skip_render(self) -> bool:
        """Whether to skip generation and storage of rendered images."""
        return self.__skip_render


class CameraHandler:
    """A class to handle connection with and recording of data from a camera."""

    def __init__(self, uuid: str, client: MQTTClient, options: Options, renderers: dict, logger: Logger):
        """
        Args:
            uuid: The UUID of the camera.
            client: The MQTT client.
            options: The parsed options from the data recorder.
            renderers: The loaded renderers for each of the supported models.
            logger: The logger from the data recorder.
        """

        self.__logger: Logger = logger.getChild(uuid)
        self.__uuid: str = uuid
        self.__client: MQTTClient = client
        self.__options: Options = options
        self.__renderers: dict[str, RendererNeuralResult] = renderers
        self.__capture_handler: CaptureHandler = CaptureHandler(self.__logger, on_capture_completed=self.__on_results_rendered)

        self.__event: Event = Event()
        self.__last_result_received: datetime = datetime.now()

        self.__topic_results: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_RESULTS)
        self.__topic_model: str = comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_MODEL)

        self.__client.message_callback_add(self.__topic_results, lambda client, user_data, message: self.__on_message_result(message))
        self.__client.message_callback_add(self.__topic_model, lambda client, user_data, message: self.__on_message_model(message))

        if self.__options.max_frequency is None:
            self.__setup_capture_all()
        else:
            self.__setup_capture_selective()

    @property
    def uuid(self) -> str:
        """The UUID of the camera."""

        return self.__uuid

    def close(self) -> None:
        """Perform the teardown for this handler."""

        if self.__options.max_frequency is None:
            self.__teardown_capture_all()
        else:
            self.__teardown_capture_selective()

    def __subscribe(self) -> None:
        """Subscribe to topics for this camera."""

        self.__client.subscribe(self.__topic_results)
        
        if not self.__options.skip_render:
            self.__client.subscribe(self.__topic_model)

    def __unsubscribe(self) -> None:
        """Unsubscribe from topics for this camera."""

        self.__client.unsubscribe(self.__topic_results)
        
        if not self.__options.skip_render:
            self.__client.unsubscribe(self.__topic_model)

    def __on_message_result(self, message: MQTTMessage) -> None:
        """Message callback for a result message.

        Decodes the message, stores some data directly to the output directory, and relays it to `capture_handler`.

        Args:
            message: The message with a `comms.ResultMessage` payload.
        """

        timestamp: datetime = datetime.now()
        self.__last_result_received = timestamp

        result: comms.ResultMessage = comms.ResultMessage.from_buffer(message.payload)

        output_directory: Path = self.__get_output_directory(timestamp)
        date_string_file: str = timestamp.strftime(file_timestamp_format)

        self.__logger.info(f'Storing data to: {output_directory}/{date_string_file}_...')
        output_directory.joinpath(f'{date_string_file}_clean.jpg').write_bytes(result.image)
        output_directory.joinpath(f'{date_string_file}_boxes.json').write_text(encode_boxes_as_json(result.boxes), encoding='utf-8')

        if not self.__options.skip_render:
            if not self.__capture_handler.has_renderer:
                self.__logger.warning('Unable to record rendered data unless renderer is set!')

            self.__capture_handler.on_data(result, timestamp)

        self.__event.set()

    def __on_message_model(self, message: MQTTMessage) -> None:
        """Message callback for a camera's model message.
        
        Determines the required `cslics_utilities.RendererNeuralResult` and updates the `capture_handler` to use it.

        Args:
            message: The message with a `comms.ModelMessage` payload.
        """

        message: comms.ModelMessage = comms.ModelMessage.from_buffer(message.payload)

        renderer: Optional[RendererNeuralResult] = self.__renderers.get(message.name)

        if renderer is None:
            self.__logger.error(f'Unable to fetch renderer for unknown model: {message.name}')

            return
        
        self.__capture_handler.set_renderer(renderer)

    def __on_results_rendered(self, capture_result: CaptureResult) -> None:
        """Callback for when the processing and rendering of a captured sample has been completed.
        
        Args:
            uuid: The UUID of the camera.
            capture_result: The completed `cslics_utilities.CaptureResult`.
        """

        date_string_file: str = capture_result.timestamp.strftime(file_timestamp_format)
        output_directory: Path = self.__get_output_directory(capture_result.timestamp)

        output_directory.joinpath(f'{date_string_file}_rendered.jpg').write_bytes(capture_result.image_rendered)

    def __get_output_directory(self, timestamp: datetime) -> Path:
        """Get the output directory for a capture.

        Args:
            timestamp: The time the capture result was received.
            uuid: The UUID of the camera.

        Returns:
            The output directory.
        """

        # The path should be /path/to/output/<UUID>/<year-month-day>/<hour>/<filename>.<extension>
        date_string_folder: str = timestamp.strftime(folder_timestamp_format)

        directory: Path = self.__options.output_path.joinpath(self.__uuid, date_string_folder, f'{timestamp.hour:02}')
        directory.mkdir(parents = True, exist_ok = True)

        return directory
    
    def __setup_capture_all(self) -> None:
        """Set up for capturing all results."""

        self.__subscribe()

    def __teardown_capture_all(self) -> None:
        """Perform the tear down from an all capture set up."""

        self.__unsubscribe()

    def __setup_capture_selective(self) -> None:
        """Set up the selective capture thread."""

        self.__close_requested: bool = False

        self.__thread: Thread = Thread(name=self.uuid, target=self.__selective_capture_loop)
        self.__thread.start()
    
    def __teardown_capture_selective(self) -> None:
        """Perform the teardown necessary for the selective capture thread."""

        self.__close_requested = True
        self.__event.set()
        self.__thread.join()

    def __subscribe_and_await_capture(self) -> None:
        """Subscribe to the result message, await any event indefinitely, and unsubscribe."""

        self.__subscribe()

        # This event could either be notification of a received capture or a request to shutdown.
        self.__event.wait()

        self.__unsubscribe()

    def __selective_capture_loop(self) -> None:
        """The thread loop for the selective capture process."""

        filter_timedelta: timedelta = timedelta(hours=1.0 / self.__options.max_frequency)

        while not self.__close_requested:
            self.__subscribe_and_await_capture()

            next_capture: datetime = self.__last_result_received + filter_timedelta
            wait_seconds: float = (next_capture - datetime.now()).total_seconds()

            if wait_seconds > 0.0:
                self.__event.clear()
                self.__event.wait(timeout=wait_seconds)


class CSLICSDataRecorder:
    """The CSLICS Science Data Recorder.
    
    This class subscribes to CSLICS vision processors on the MQTT broker, sets them to science mode and records the results.
    """

    def __init__(self, options: Options, logger: Logger):
        """
        Args:
            options: The command line parameters for this program.
            logger: The `Logger` to make a child from.
        """

        self.__logger: Logger = logger.getChild(CSLICSDataRecorder.__name__)
        self.__options: Options = options

        self.__running: bool = True
        self.__interruption_event = threading.Event()

        self.__renderers: dict[str, RendererNeuralResult] = self.__prepare_neural_renderers()
        self.__camera_handlers: List[CameraHandler] = []

        self.__camera_ids: List[str] = self.__read_camera_uuids_from_conf()

        if len(self.__camera_ids) == 0:
            raise Exception(f'No CSLICS camera UUIDs included in file: {self.__options.config_path}')
        
        try:
            self.__options.output_path.mkdir(parents = True, exist_ok = True)
        except:
            raise Exception(f'Unable to create directory at path: {self.__options.output_path}')
        
        self.__client: MQTTClient
        self.__broker_connected: bool = False
        
        self.__thread = threading.Thread(target=self.__loop, name='science_mode_pinger')
        self.__thread.start()

    def __prepare_neural_renderers(self) -> dict[str, RendererNeuralResult]:
        """Instantiate a `cslics_utilities.RendererNeuralResult` for each model in the `self.__options.models_path`.
        
        Returns:
            A dictionary which maps each model name to the instantiated `cslics_utilities.RendererNeuralResult`.
        """

        if self.__options.skip_render:
            return {}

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
        """Parse the file at `self.__options.config_path` and return the targetted camera UUIDs in a list.

        Returns:
            The list of camera UUIDs.
        """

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
    
    def __on_disconnect(self, client: MQTTClient, userdata, disconnect_flags, reason_code, properties) -> None:
        """The callback for disconnection of the MQTT client from the broker.

        Notifies the main thread that this has occurred.
        """

        if not self.__broker_connected or not self.__running:
            return
        
        self.__logger.error('Lost connection to the MQTT broker!')
        self.__client.loop_stop()

        self.__close_camera_handlers()
        
        self.__broker_connected = False
        self.__interruption_event.set()

    def __connect_to_mqtt(self) -> bool:
        """Establish the connection with the MQTT broker.

        Returns:
            If the connection process was not cancelled before completing successfully.
        """

        self.__logger.info(f'Connecting to MQTT broker at {self.__options.broker_host}:{self.__options.broker_port}')
        
        client_id = SOFTWARE_NAME + '_' + ''.join(random.choice('0123456789ABCDEF') for i in range(16))

        self.__client = MQTTClient(CallbackAPIVersion.VERSION2, client_id)
        self.__client.on_disconnect = self.__on_disconnect

        connected: bool = False
        
        while self.__running and not connected:
            try:
                self.__client.connect(self.__options.broker_host, self.__options.broker_port)
                connected = True
            except:
                self.__interruption_event.wait(5.0)
                self.__interruption_event.clear()
        
        if connected:
            self.__logger.info(f'Connection successful!')
            self.__setup_camera_handlers()
            self.__client.loop_start()
        
        return connected

    def __setup_camera_handlers(self) -> None:
        """Instantiate a camera handler for each UUID loaded from the configuration."""

        for uuid in self.__camera_ids:
            self.__camera_handlers.append(CameraHandler(uuid, self.__client, self.__options, self.__renderers, self.__logger))

    def __close_camera_handlers(self) -> None:
        """Shutdown all active camera handlers"""

        for handler in self.__camera_handlers:
            handler.close()

        self.__camera_handlers.clear()

    def shutdown(self) -> None:
        """Initiate the shutdown of the data recorder."""

        self.__running = False
        self.__interruption_event.set()

    def __loop(self) -> None:
        """The loop for handling setting the cameras into science mode.
        
        Sends the message to deactivate science mode and terminates when the shutdown event is received.
        """

        while self.__running:
            if not self.__broker_connected:
                self.__broker_connected = self.__connect_to_mqtt()
                continue

            for uuid in self.__camera_ids:
                self.__logger.info(f'Pinging camera: {uuid}...')
                self.__client.publish(comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_SCIENCE), comms.pack_bool_message(True), retain=True)
            
            self.__interruption_event.wait(science_mode_ping_time)
            self.__interruption_event.clear()
        
        if self.__broker_connected:
            self.__logger.info('Deactivating science mode...')
            
            for uuid in self.__camera_ids:
                self.__client.publish(comms.get_topic_for_camera(uuid, comms.TOPIC_POSTFIX_SCIENCE), comms.pack_bool_message(False), retain=True)

            self.__close_camera_handlers()
            self.__client.disconnect()
        
        self.__logger.info('Shutting down...')


def main() -> None:
    """The application main function.
    
    Sets up logging and starts the Science Data Recorder.

    Awaits a kill signal from the console before shutting down the Science Data Recorder gracefully.
    """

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
