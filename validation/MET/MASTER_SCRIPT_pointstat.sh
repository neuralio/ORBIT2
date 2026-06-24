#!/bin/bash

# Activate env
conda init bash
source ~/.bashrc
conda activate hyperlocal

export WORK_DIR=./validation/MET

export FIRST_CYCLE=20230501
export LAST_CYCLE=20230503

while [[ $FIRST_CYCLE -le $LAST_CYCLE ]]; do

export YEAR=$(echo $FIRST_CYCLE | cut -c1-4)
export MONTH=$(echo $FIRST_CYCLE | cut -c5-6)
export DAY=$(echo $FIRST_CYCLE | cut -c7-8)

sh ${WORK_DIR}/Complete_Met_Run_pointstat.sh ${YEAR}${MONTH}${DAY}12

export FIRST_CYCLE=$(date -u +"%Y%m%d" -d "${YEAR}${MONTH}${DAY} +1 day" )

done

