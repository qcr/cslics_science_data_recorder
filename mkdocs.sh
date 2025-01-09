#!/bin/bash

rm -rf docs/
pdoc3 --html cslics_data_recording cslics_mqtt cslics_utilities -c show_source_code=False -o ./docs
