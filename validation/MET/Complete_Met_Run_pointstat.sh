#!/bin/bash

set -x

export INIT_DATE=${1} # Date in YYYYMMDDHH format
export INIT_YEAR=$(echo ${INIT_DATE} | cut -c1-4)
export INIT_MONTH=$(echo ${INIT_DATE} | cut -c5-6)
export INIT_DAY=$(echo ${INIT_DATE} | cut -c7-8)
export INIT_HOUR=$(echo ${INIT_DATE} | cut -c9-10)

#--- Run MET for GEFS forecasts

sh ./validation/MET/GEFS/met_run_pointstat.sh ${INIT_HOUR} ${INIT_YEAR}-${INIT_MONTH}-${INIT_DAY}

#--- Run MET for forecasts downscaled with Neuralio AI model

sh ./validation/MET/NEURALIO_MODEL/met_run_pointstat.sh ${INIT_HOUR} ${INIT_YEAR}-${INIT_MONTH}-${INIT_DAY} ORBIT2

#--- Remove unecessary files
rm -f ./validation/OUTPUT_MET/pointstat/GEFS/${INIT_HOUR}/${INIT_YEAR}${INIT_MONTH}${INIT_DAY}/point_stat_*
rm -f ./validation/OUTPUT_MET/pointstat/NEURALIO_MODEL/ORBIT2/${INIT_HOUR}/${INIT_YEAR}${INIT_MONTH}${INIT_DAY}/point_stat_*
