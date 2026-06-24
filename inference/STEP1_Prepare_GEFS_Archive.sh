#!/bin/bash

export SCRIPTS_DIR=./inference
export START_DATE=20230501 # Date in YYYYMMDD format
export FINAL_DATE=20230503

while [[ $START_DATE -le $FINAL_DATE ]]; do

 export year=$(echo $START_DATE | cut -c1-4)
 export month=$(echo $START_DATE | cut -c5-6)
 export day=$(echo $START_DATE | cut -c7-8)

 ksh ${SCRIPTS_DIR}/STEP1_Download_GEFS_Data_Archive.sh 00 ${year}${month}${day}
 ksh ${SCRIPTS_DIR}/STEP2_Process_GEFS_Input_Archive.sh 00 ${year}${month}${day} 

 export START_DATE=$(date -u +"%Y%m%d" -d "${year}${month}${day} +1 day" )

done
