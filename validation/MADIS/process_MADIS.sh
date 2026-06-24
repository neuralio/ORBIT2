#!/bin/bash

set -x

export START_DATE=${1} ### Date in YYYYMMDDHH format
export FINAL_DATE=${2}

export DATA_PATH=./validation/DATA/MADIS/metar
export OUTPUT=./validation/DATA/MADIS/metar/processed_data
if [ ! -d ${OUTPUT} ]; then mkdir -p ${OUTPUT}; fi

while [[ $START_DATE -le $FINAL_DATE ]]; do

export year=$(echo $START_DATE | cut -c1-4)
export month=$(echo $START_DATE | cut -c5-6)
export day=$(echo $START_DATE | cut -c7-8)
export hour=$(echo $START_DATE | cut -c9-10)

if [ -f ${DATA_PATH}/${year}${month}${day}_${hour}00 ]; then

madis2nc ${DATA_PATH}/${year}${month}${day}_${hour}00 ${OUTPUT}/madis_${year}${month}${day}_${hour}00.nc -type metar -v 2

fi

export next_date=$(date -u +"%Y%m%d %H" -d "${year}${month}${day} ${hour} +1 hour" )
export START_DATE=$(echo ${next_date} | cut -c1-8)$(echo ${next_date} | cut -c10-11)

done

