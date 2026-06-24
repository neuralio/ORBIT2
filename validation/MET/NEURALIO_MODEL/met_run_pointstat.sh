#!/bin/bash 
set -x 
export LC_TIME=en_US.UTF-8
export OMP_NUM_THREADS=16

export Initialization_Date=${2}
export Initialization_Year=$(echo ${Initialization_Date} | cut -c1-4)
export Initialization_Month=$(echo ${Initialization_Date} | cut -c6-7)
export Initialization_Day=$(echo ${Initialization_Date} | cut -c9-10)
export Initialization_Hour=${1}
export MODEL_NAME=${3}

export CONFIGURE=./validation/MET/NEURALIO_MODEL
export MADIS_DIR=./validation/DATA/MADIS/metar/processed_data # Location of MADIS
export MADIS_STAT=./validation/OUTPUT_MET/pointstat/NEURALIO_MODEL/${MODEL_NAME}               # output dir for point stat 
export INPUT=./inference/DATA/DOWNSCALED/GEFS/${Initialization_Hour}/${Initialization_Year}${Initialization_Month}${Initialization_Day}/control_member/${MODEL_NAME}
export OUTPUT_POINTSTAT=${MADIS_STAT}/${Initialization_Hour}/${Initialization_Year}${Initialization_Month}${Initialization_Day}

#------------------------------------------------------------------#
export run_stat_analysis=yes
export run_filter=yes  # get all in  one file 
#--------------------------------------------------------------------------------------------#

if [ ${run_stat_analysis} == "yes" ]; then

if [ -d ${OUTPUT_POINTSTAT} ] ; then rm -rf ${OUTPUT_POINTSTAT}; fi
 mkdir -p ${OUTPUT_POINTSTAT}
 cd ${OUTPUT_POINTSTAT}

for fhr in $(seq -s " " -f %03g 0 3 168); do

 export fdate=$(date -u +"%Y%m%d %H" -d "${Initialization_Year}${Initialization_Month}${Initialization_Day} ${Initialization_Hour} +${fhr} hour" )
 export year=$(echo ${fdate} | cut -c1-4)
 export month=$(echo ${fdate} | cut -c5-6)
 export day=$(echo ${fdate} | cut -c7-8)
 export hour=$(echo ${fdate} | cut -c10-11)
 
 point_stat ${INPUT}/GEFS_f${fhr}.nc ${MADIS_DIR}/madis_${year}${month}${day}_${hour}00.nc ${CONFIGURE}/PointStatConfig_default -outdir ${OUTPUT_POINTSTAT} -v 3
 
done # for fhr

fi # for met

if [ ${run_filter} == "yes" ]; then 

 if [ -d ${OUTPUT_POINTSTAT}/stat ]; then rm -rf ${OUTPUT_POINTSTAT}/stat ; fi 
 mkdir -p ${OUTPUT_POINTSTAT}/stat
 cd ${OUTPUT_POINTSTAT}/stat

 for fhr in $(seq -s " " -f %03g 0 3 168); do 

 stat_analysis -lookin ${OUTPUT_POINTSTAT}   \
 -job filter -line_type CNT -column MAE \
 -fcst_lead ${fhr} \
 -dump_row  ${OUTPUT_POINTSTAT}/stat/${fhr}_filter.stat -v 2

 stat_analysis -lookin ${OUTPUT_POINTSTAT}   \
 -job filter -line_type CTS -column PODY \
 -fcst_lead ${fhr} \
 -dump_row  ${OUTPUT_POINTSTAT}/stat/${fhr}_filter_cts.stat -v 2

 done # for fhr

##--- Combine stats in 1 file

for fhr in $(seq -s " " -f %03g 0 3 168); do

if [ ${fhr} -ne 0 ]; then
echo Fourecast hour is: ${fhr} 
sed 1d ${OUTPUT_POINTSTAT}/stat/${fhr}_filter.stat >> ${OUTPUT_POINTSTAT}/stat/${fhr}_filter_clear.stat
sed 1d ${OUTPUT_POINTSTAT}/stat/${fhr}_filter_cts.stat >> ${OUTPUT_POINTSTAT}/stat/${fhr}_filter_cts_clear.stat
rm -f  ${OUTPUT_POINTSTAT}/stat/${fhr}_filter.stat ${OUTPUT_POINTSTAT}/stat/${fhr}_filter_cts.stat
fi 

done # Done for fhr_upp 

if [ -f  ${OUTPUT_POINTSTAT}/stat/test_t ]; then rm -f ${OUTPUT_POINTSTAT}/stat/test_t; fi
if [ -f ${OUTPUT_POINTSTAT}/stat/combine_all.txt ]; then rm -f ${OUTPUT_POINTSTAT}/stat/combine_all.txt; fi

for fhr in $(seq -s " " -f %03g 0 3 168); do

cat ${OUTPUT_POINTSTAT}/stat/${fhr}_filter_clear.stat  >> ${OUTPUT_POINTSTAT}/stat/test_t
cat ${OUTPUT_POINTSTAT}/${domains}/${fhr}_filter_cts_clear.stat  >> ${OUTPUT_POINTSTAT}/stat/test_t_cts

done # for fhr

cat ${OUTPUT_POINTSTAT}/stat/000_filter.* ${OUTPUT_POINTSTAT}/stat/test_t >>  ${OUTPUT_POINTSTAT}/stat/combine_all.txt
cat ${OUTPUT_POINTSTAT}/stat/000_filter_cts* ${OUTPUT_POINTSTAT}/stat/test_t_cts >> ${OUTPUT_POINTSTAT}/stat/combine_all_cts.txt

fi # for filter
