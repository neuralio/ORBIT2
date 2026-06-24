#!/bin/sh
set -x

######################################################################################
#                                                                                    #
#            Script Controling The Downloading of the GEFS Model Data                #
#                   Neuralio AI Numerical Weather Prediction                         #
#                                                                                    #
######################################################################################

######################################################################################
echo 'Download GEFS Data Refering to :' $1 ' UTC Initial Condition'
######################################################################################

ulimit -s unlimited


# Defining Environmental Variables
#################################################################################################################

export SCRIPTS=./inference
export GEFS_DATA=./DATA/GEFS/Rwanda
export UPP=${SCRIPTS}
export crop_domain=yes
export lat_min=-6.7
export lat_max=2.7
export lon_min=24.6
export lon_max=34.4

#--- Define function

retry_wget() {
    url=$1
    max_retries=${2:-10} # Default to 50 retries if not provided
    wait_time=${3:-3}   # Default wait time is 3 seconds
    attempt=0

    while true; do
        echo "Attempt $((attempt + 1)) to download $url"
        wget --no-check-certificate "$url"
        if [[ $? -eq 0 ]]; then
            echo "Download successful: $url"
            break
        fi
        attempt=$((attempt + 1))
        if [[ $attempt -ge $max_retries ]]; then
            echo "Maximum retries reached. Exiting."
            return 1
        fi
        echo "Download failed. Retrying in $wait_time seconds..."
        sleep $wait_time
    done
}


# Finding the Today Date
##################################################################################################################

Today_Date=${2} # Date in YYYYMMDD format
Today_Year=`echo ${Today_Date} |cut -c1-4`
Today_Month=`echo ${Today_Date} |cut -c5-6`
Today_Day=`echo ${Today_Date} |cut -c7-8`

# Download GEFS Meteo Data (control member)
##################################################################################################################

#--- 0.5 degrees

mkdir -p ${GEFS_DATA}/${1}/${Today_Year}${Today_Month}${Today_Day}/control_member
cd ${GEFS_DATA}/${1}/${Today_Year}${Today_Month}${Today_Day}/control_member

for fhr in $(seq -s " " -f %03g 0 3 168);do

  retry_wget https://noaa-gefs-pds.s3.amazonaws.com/gefs.${Today_Year}${Today_Month}${Today_Day}/${1}/atmos/pgrb2ap5/gec00.t${1}z.pgrb2a.0p50.f${fhr} 

  #--- Crop if requested
  if [ ${crop_domain} == "yes" ]; then

  cdo -O sellonlatbox,${lon_min},${lon_max},${lat_min},${lat_max} gec00.t${1}z.pgrb2a.0p50.f${fhr} CROP_gec00.t${1}z.pgrb2a.0p50.f${fhr}
  rm -f gec00.t${1}z.pgrb2a.0p50.f${fhr}
  mv CROP_gec00.t${1}z.pgrb2a.0p50.f${fhr} gec00.t${1}z.pgrb2a.0p50.f${fhr}

  fi

done

