#!/bin/bash

set -x

export Today_Date=${2} # Date in YYYYMMDD format
Today_Year=`echo ${Today_Date} |cut -c1-4`
Today_Month=`echo ${Today_Date} |cut -c5-6`
Today_Day=`echo ${Today_Date} |cut -c7-8`

export SCRIPTS=./inference
export TARGET_GRID=${SCRIPTS}/target_grid.txt

######################
### Control Member ###
######################

export GEFS_DATA=./DATA/GEFS/Rwanda/${1}/${Today_Year}${Today_Month}${Today_Day}/control_member
export OUTPUT=./DATA/GEFS/Rwanda/${1}/${Today_Year}${Today_Month}${Today_Day}/control_member/MODEL_INPUT

if [ ! -d ${OUTPUT} ]; then mkdir -p ${OUTPUT}; fi

#--- Process

for fhr in $(seq -s " " -f %03g 0 3 168);do

  cdo -O selname,2t,2r,tcc ${GEFS_DATA}/gec00.t${1}z.pgrb2a.0p50.f${fhr} ${OUTPUT}/tmp_GEFS_f${fhr}.grib2
  cdo -O remapnn,${TARGET_GRID} ${OUTPUT}/tmp_GEFS_f${fhr}.grib2 ${OUTPUT}/GEFS_f${fhr}.grib2
  rm -f ${OUTPUT}/tmp*  

done

#--- Convert to zarr
python ${SCRIPTS}/convert_grib_to_zarr.py ${OUTPUT}


