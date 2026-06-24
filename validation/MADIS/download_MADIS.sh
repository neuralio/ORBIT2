#!/bin/bash
ulimit -s unlimited
set -x

export SCRIPTS_DIR=./validation/MADIS
export START_DATE=${1} # Date in YYYYMMDDHH format
export FINAL_DATE=${2}

export MADIS_DATA=./validation/DATA/MADIS/metar
if [ ! -d  ${MADIS_DATA} ]; then mkdir -p ${MADIS_DATA}; fi

while [[ $START_DATE -le $FINAL_DATE ]]; do

 export year=$(echo $START_DATE | cut -c1-4)
 export month=$(echo $START_DATE | cut -c5-6)
 export day=$(echo $START_DATE | cut -c7-8)
 export hour=$(echo $START_DATE | cut -c9-10)

 # METAR INCLUDES METAR,SAO, MESO, COOP and little-r is outpouted in one dir called metar

 # GET METAR FROM ARCHIVE
 wget --no-check-certificate --directory-prefix=$MADIS_DATA https://madis-data.ncep.noaa.gov/madisPublic1/data/archive/${year}/${month}/${day}/point/metar/netcdf/${year}${month}${day}_${hour}00.gz
     
 gunzip $MADIS_DATA/${year}${month}${day}_${hour}00.gz
      
 export next_date=$(date -u +"%Y%m%d %H" -d "${year}${month}${day} ${hour} +1 hour" )
 export START_DATE=$(echo ${next_date} | cut -c1-8)$(echo ${next_date} | cut -c10-11)

done
