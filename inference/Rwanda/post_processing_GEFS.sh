#!/bin/bash

set -x

export INIT_HOUR=${1}
export INIT_DATE=${2}
export DATA_PATH=./inference/DATA/DOWNSCALED/GEFS/Rwanda/${INIT_HOUR}/${INIT_DATE}/control_member/ORBIT2
export GRIDFILE=./inference/Rwanda/target_grid.txt

for fhr in $(seq -s " " -f %03g 0 3 168);do

 export fdate=$(date -u +"%Y%m%d %H" -d "${INIT_DATE} ${INIT_HOUR} +${fhr} hour" )
 export year=$(echo ${fdate} | cut -c1-4)
 export month=$(echo ${fdate} | cut -c5-6)
 export day=$(echo ${fdate} | cut -c7-8)
 export hour=$(echo ${fdate} | cut -c10-11)

 cdo -O -setcalendar,standard -settime,${hour}:00:00 -setdate,${year}-${month}-${day} ${DATA_PATH}/downscaled_t2m_f${fhr}_no_levels.nc ${DATA_PATH}/GEFS_f${fhr}.nc
 rm -f  ${DATA_PATH}/tmp* ${DATA_PATH}/downscaled_t2m_f${fhr}_no_levels.nc 

done
