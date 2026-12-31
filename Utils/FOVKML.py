""" Make a KML file outlining the field of view of the camera. """


from __future__ import print_function, division, absolute_import, unicode_literals

import os
import sys

import numpy as np

import RMS.ConfigReader as cr
from RMS.Formats.Platepar import Platepar
from RMS.Routines.MaskImage import loadMask
from RMS.Routines.FOVArea import fovArea


# Largest distance of the plotted area from the station (m). Meteors further away are too faint to be recorded, due
#   to the distance and the extinction close to the horizon
FOV_MAX_RANGE = 350000


def rangeElevationLimit(station_elev, area_ht, max_range=FOV_MAX_RANGE, elev_limit=5):
    """ Compute the elevation above the horizon at which the line of sight reaches the given height at the largest
        range. The lines of sight below it reach the height further away.

    Arguments:
        station_elev: [float] Height of the station (m).
        area_ht: [float] Height of the area (m).

    Keyword arguments:
        max_range: [float] Largest range from the station (m).
        elev_limit: [float] The smallest elevation which can be returned (deg). 5 degrees by default.

    Return:
        [float] Elevation above the horizon (deg).
    """

    # Solve the triangle between the centre of a spherical Earth, the station and the point at the largest range
    earth_radius = 6371000.0
    r_station = earth_radius + station_elev
    r_area = earth_radius + area_ht
    sin_elev = (r_area**2 - r_station**2 - max_range**2)/(2*r_station*max_range)

    return max(elev_limit, np.degrees(np.arcsin(np.clip(sin_elev, -1, 1))))


def fovKML(dir_path, platepar, mask=None, area_ht=100000, side_points=10, plot_station=True, decimal_height=False):
    """ Given a platepar file and a mask file, make a KML file outlining the camera FOV, up to the range of
        FOV_MAX_RANGE from the station.

    Arguments:
        dir_path: [str] Path where the KML file will be saved.
        platepar: [Platepar object]

    Keyword arguments:
        mask: [Mask object] Mask object, None by default.
        area_ht: [float] Height in meters of the computed area.
        side_points: [int] How many points to use to evaluate the FOV on each side of the image. Normalized
            to the longest side.
        plot_station: [bool] Plot the location of the station. True by default.
        decimal_height: [bool] Save area polygon height in decimal form (3 decimal places). False by default.
        
    Return:
        kml_path: [str] Path to the saved KML file.

    """

    # Find lat/lon/elev describing the view area. A side is empty when the mask covers it completely
    #   (or the whole image), and an empty side cannot be unpacked below
    elev_limit = rangeElevationLimit(platepar.elev, area_ht)
    polygon_sides = [side for side in fovArea(platepar, mask, area_ht, side_points, elev_limit=elev_limit)
        if len(side)]

    # Make longitude in the same wrap region
    lon_list = []
    for side in polygon_sides:
        side = np.array(side)
        lat, lon, elev = side.T
        lon_list += lon.tolist()
    
    # Unwrap longitudes
    lon_list = np.degrees(np.unwrap(2*np.radians(lon_list))/2)

    # Assign longitudes back to the proper sides
    prev_len = 0
    polygon_sides_lon_wrapped = []
    for side in polygon_sides:
        side = np.array(side)
        lat, _, elev = side.T

        # Extract the wrapped longitude
        lon = lon_list[prev_len:prev_len + len(lat)]

        side = np.c_[lat, lon, elev]
        polygon_sides_lon_wrapped.append(side.tolist())

        prev_len += len(lat)

    polygon_sides = polygon_sides_lon_wrapped


    # List of polygons to plot
    polygon_list = []


    # Join points from all sides to create the collection area at the given height
    area_vertices = []
    for side in polygon_sides:
        for side_p in side:
            area_vertices.append(side_p)

    polygon_list.append(area_vertices)


        
    # If the station is plotted, connect every side to the station
    if plot_station:
        
        for side in polygon_sides:

            side_vertices = []

            # Add coordinates of the station (first point)
            side_vertices.append([platepar.lat, platepar.lon, platepar.elev])

            for side_p in side:
                side_vertices.append(side_p)        

            # Add coordinates of the station (last point)
            side_vertices.append([platepar.lat, platepar.lon, platepar.elev])

            polygon_list.append(list(side_vertices))



    ### MAKE A KML ###

    kml = "<?xml version='1.0' encoding='UTF-8'?><kml xmlns='http://earth.google.com/kml/2.1'><Folder><name>{:s}</name><open>1</open><Placemark id='{:s}'>".format(platepar.station_code, platepar.station_code) \
        + """
                 <Style id='camera'>
                  <LineStyle>
                <width>1.5</width>
                  </LineStyle>
                  <PolyStyle>
                <color>40000800</color>
                  </PolyStyle>
                </Style>
                <styleUrl>#camera</styleUrl>\n""" \
        + "<name>{:s}</name>\n".format(platepar.station_code) \
        + "                <description>Area height: {:g} km\n".format(round(area_ht/1000, 3)
                                                                       if decimal_height else int(area_ht/1000))

    # Only add station info if the station is plotted
    if plot_station:
        kml += "Longitude: {:10.6f} deg\n".format(platepar.lat) \
             + "Latitude:  {:11.6f} deg\n".format(platepar.lon) \
             + "Altitude: {:.2f} m\n".format(platepar.elev) \

    kml += """
    </description>
    
    <MultiGeometry>"""


    ### Plot all polygons ###
    for polygon_points in polygon_list:

        # Nothing to draw for an empty polygon (e.g. a fully masked FOV)
        if not polygon_points:
            continue

        kml += \
"""    <Polygon>
        <extrude>0</extrude>
        <altitudeMode>absolute</altitudeMode>
        <outerBoundaryIs>
            <LinearRing>
                <coordinates>\n"""

        # KML polygon must be a closed loop with identical first and last points
        if polygon_points[0] != polygon_points[-1]:
            polygon_points.append(polygon_points[0])

        for p_lat, p_lon, p_elev in polygon_points:
            kml += "                    {:.6f},{:.6f},{:.0f}\n".format(p_lon, p_lat, p_elev)

        kml += \
"""                </coordinates>
            </LinearRing>
        </outerBoundaryIs>
    </Polygon>"""
    ### ###


    kml += \
"""    </MultiGeometry>
    </Placemark>
    </Folder>
    </kml> """
    ###


    # Save the KML file to the directory with the platepar
    kml_path = os.path.join(dir_path, "{:s}-{:g}km.kml".format(platepar.station_code, 
                                                               round(area_ht/1000, 3)
                                                               if decimal_height else int(area_ht/1000)))
    with open(kml_path, 'w') as f:
        f.write(kml)

    print("KML saved to:", kml_path)


    return kml_path



if __name__ == "__main__":

    import argparse

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="""Compute the FOV area given the platepar and mask files. \
        """, formatter_class=argparse.RawTextHelpFormatter)

    arg_parser.add_argument('input', metavar='DIR_OR_PP', type=str, \
                    help="Path to the directory where the platepar is, or path to the platepar file.")

    arg_parser.add_argument('mask', metavar='MASK', type=str, nargs='?',\
                    help="Path to the mask file.")

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str, \
        help="Path to a config file which will be used instead of the default one. To load the .config file in the given data directory, write '.' (dot).")

    arg_parser.add_argument('-e', '--elev', metavar='ELEVATION', type=float, \
        help="Height of area polygon (km). 100 km by default.", default=100)

    arg_parser.add_argument('-p', '--pts', metavar='SIDE_POINT', type=int, \
        help="Number of points to evaluate on the longest side. 10 by default.", default=10)

    arg_parser.add_argument('-s', '--station', action="store_true", \
        help="""Plot the location of the station.""")
    
    arg_parser.add_argument('-d', '--decimal', action="store_true", \
        help="""Save area polygon height in decimal form (3 decimal places).""")
    
    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    # If the path to the platepar is given
    if os.path.isfile(cml_args.input):
        platepar_path = cml_args.input
        dir_path = os.path.dirname(platepar_path)

    # If the path to the directory is given
    else:
        dir_path = cml_args.input


    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, dir_path)
    

    # If the path to the directory is given, automatically locate the platepar and mask
    if not os.path.isfile(cml_args.input):

        platepar_path = None
        mask_path = None

        for file_name in os.listdir(dir_path):
            
            # Locate platepar
            if file_name == config.platepar_name:
                platepar_path = os.path.join(dir_path, file_name)

            # Locate mask
            if file_name == config.mask_file:
                mask_path = os.path.join(dir_path, file_name)

    
        if platepar_path is None:
            print("No platepar find was found in {:s}!".format(dir_path))
            sys.exit()

        else:
            print("Found platepar!")



    # Load the platepar file
    pp = Platepar()
    pp.read(platepar_path)


    # Assign mask
    mask_path = None
    if cml_args.mask is not None:
        mask_path = cml_args.mask

    # Load the mask file
    if mask_path is not None:
        mask = loadMask(mask_path)
        print("Loading mask:", mask_path)
    else:
        mask = None


    # Generate a KML file from the platepar
    fovKML(dir_path, pp, mask, area_ht=1000*cml_args.elev, side_points=cml_args.pts, \
        plot_station=cml_args.station, decimal_height=cml_args.decimal)