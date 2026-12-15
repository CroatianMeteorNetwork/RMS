""" Common math functions. """

import numpy as np

from RMS.Routines.SphericalPolygonCheck import sphericalPolygonCheck

def lineFunc(x, m, k):
    """ Linear function.
    
    Arguments:
        x: [float or ndarray] Independent variable.
        m: [float] Slope.
        k: [float] Y-intercept.

    Return:
        y: [float or ndarray] Dependant variable.
    """

    return m*x + k


def logLineFunc(x, m, k):
    """ Logarithmic linear function.

    Arguments:
        x: [float or ndarray] Independent variable.
        m: [float] Slope.
        k: [float] Y-intercept.

    Return:
        y: [float or ndarray] Dependant variable.
    """

    return 10**lineFunc(x, m, k)


def angularSeparation(ra1, dec1, ra2, dec2):
    """ Calculates the angle between two points on a sphere. Inputs in radians.

    Note that RMS.Astrometry.CyFunctions.angularSeparation has the same name but takes and
    returns degrees.
    
    Arguments:
        ra1: [float] Right ascension 1 (radians).
        dec1: [float] Declination 1 (radians).
        ra2: [float] Right ascension 2 (radians).
        dec2: [float] Declination 2 (radians).

    Return:
        [float] Angle between two coordinates (radians).
    """

    # Classical method
    # Rounding can push the cosine slightly above 1 for (nearly) coincident directions, which
    # would make arccos return NaN, so clamp it to the closed interval [-1, 1]. The clip only
    # guards the arccos domain - NaN coordinates still propagate as NaN. Note that the classical
    # form remains ill-conditioned for small angles (the float64 resolution floor is ~0.004
    # arcsec); the haversine formula below would remove both the NaN and that floor, but it
    # changes every computed separation, so the clip is kept as the minimal fix.
    cos_sep = np.sin(dec1)*np.sin(dec2) + np.cos(dec1)*np.cos(dec2)*np.cos(ra2 - ra1)

    return np.arccos(np.clip(cos_sep, -1.0, 1.0))

    # # Compute the angular separation using the haversine formula
    # #   Source: https://idlastro.gsfc.nasa.gov/ftp/pro/astro/gcirc.pro
    # deldec2 = (dec2 - dec1)/2.0
    # delra2 =  (ra2 - ra1)/2.0
    # sindis = np.sqrt(np.sin(deldec2)*np.sin(deldec2) \
    #     + np.cos(dec1)*np.cos(dec2)*np.sin(delra2)*np.sin(delra2))
    # dis = 2.0*np.arcsin(sindis) 

    # return dis

def angularSeparationDeg(ra1, dec1, ra2, dec2):
    """ Calculates the angle between two points on a sphere in degrees.

    Arguments:
        ra1: [float] Right ascension 1 (degrees).
        dec1: [float] Declination 1 (degrees).
        ra2: [float] Right ascension 2 (degress).
        dec2: [float] Declination 2 (degrees).

    Return:
        [float] Angle between two coordinates (degrees).
    """

    ra1_rad, dec1_rad = np.radians(ra1), np.radians(dec1)
    ra2_rad, dec2_rad = np.radians(ra2), np.radians(dec2)


    return np.degrees(angularSeparation(ra1_rad, dec1_rad, ra2_rad, dec2_rad))


def angularSeparationVect(vect1, vect2):
    """ Calculates angle between vectors in radians. """

    # The dot product gives |a||b|cos(theta). If the vectors are not normalized the
    # magnitude term will incorrectly scale the value passed to arccos which can
    # yield wildly wrong angles (and even NaNs if the product exceeds 1).  Ensure
    # both vectors are normalized before evaluating the inverse cosine and clip
    # the dot product into the valid range to avoid numerical issues.
    vect1_norm = vect1/np.linalg.norm(vect1)
    vect2_norm = vect2/np.linalg.norm(vect2)

    # Numerical precision can push the dot product slightly outside the range,
    # so clamp it to the closed interval [-1, 1].
    dot_prod = np.clip(np.dot(vect1_norm, vect2_norm), -1.0, 1.0)

    return np.abs(np.arccos(dot_prod))



### VECTORS ###
##############################################################################################################


def vectNorm(vect):
    """ Convert a given vector to a unit vector. """

    return vect/vectMag(vect)



def vectMag(vect):
    """ Calculate the magnitude of the given vector. """

    return np.linalg.norm(vect)



def vectorIntersectsPyramid(start_point, end_point, pyramid_apex, pyramid_corners, tolerance=1e-9):

    """ Check whether a line segment intersects an arbitrary infinite convex polygonal pyramid,

    Arguments:
        start_point: [ndarray] Start point of the segment in 3D space.
        end_point: [ndarray] End point of the segment in 3D space.
        pyramid_apex: [ndarray] Apex of the pyramid in 3D space.
        pyramid_corners: [ndarray] At least three points defining the pyramid cross-section, in cyclic order.
            The points must describe a convex polygon around the forward direction.

    Keyword arguments:
        tolerance: [float] Signed-distance tolerance for points on a plane.

    Return:
        [bool] True if the segment intersects or lies within the pyramid, false otherwise.

    """

    # Convert inputs once, and reject malformed or non-finite geometry
    start_point = np.asarray(start_point, dtype=np.float64)
    end_point = np.asarray(end_point, dtype=np.float64)
    pyramid_apex = np.asarray(pyramid_apex, dtype=np.float64)
    pyramid_corners = np.asarray(pyramid_corners, dtype=np.float64)


    # Check that the vector start point and end point are defined in 3 dimensions
    if start_point.shape != (3,) or end_point.shape != (3,):
        return False

    # Check that the origin of the pyramid (i.e. the station) is defined in 3 dimensions
    if  pyramid_apex.shape != (3,):
        return False

    # Require at least three 3D corners to define a polygonal cross-section
    if pyramid_corners.ndim != 2 or pyramid_corners.shape[1] != 3 or len(pyramid_corners) < 3:
        return False

    # Check that all points are finite, otherwise the intersection test will fail
    if (not np.all(np.isfinite(start_point)) or not np.all(np.isfinite(end_point))
            or not np.all(np.isfinite(pyramid_apex))
            or not np.all(np.isfinite(pyramid_corners))):
        return False

    # Start with the complete segment, then clip it against every plane of the pyramid
    t_enter = 0.0
    t_exit = 1.0

    start_relative = start_point - pyramid_apex
    end_relative = end_point - pyramid_apex

    # The average corner direction excludes the apex and gives an inward, forward direction
    forward = np.mean(pyramid_corners - pyramid_apex, axis=0)
    forward_mag = np.linalg.norm(forward)

    # Check that the vector has some length, so that a direction must exist
    if forward_mag == 0.0:
        return False

    # Normalise
    forward = vectNorm(forward)

    plane_normals = []

    # Construct one side plane for each pair of adjacent corners
    for i in range(len(pyramid_corners)):

        # Pick corners, wrapping around
        corner_a = pyramid_corners[i] - pyramid_apex
        corner_b = pyramid_corners[(i + 1)%len(pyramid_corners)] - pyramid_apex

        # Compute the perpendicular vector to the plane defined by the two corners and the apex
        normal = np.cross(corner_a, corner_b)
        normal_mag = np.linalg.norm(normal)

        if normal_mag == 0.0:
            return False

        normal = vectNorm(normal)

        # Corners need not be supplied in a particular winding, but the pyramid centre
        # must lie on the inward side of every plane
        if np.dot(normal, forward) < 0.0:
            normal = -normal

        # Add this vector to the list of plane normals
        plane_normals.append(normal)


    # If the segment's parameter interval remains non-empty after clipping against all planes, and
    # the forward facing half-space, then the segment intersects the pyramid (which includes being
    # wholly within the pyramid).

    for normal in plane_normals + [forward]:
        # Compute the signed perpendicular distances from the plane associated with this normal
        start_distance, end_distance = np.dot(normal, start_relative), np.dot(normal, end_relative)
        distance_delta = end_distance - start_distance

        if abs(distance_delta) <= tolerance:
            if start_distance < -tolerance:
                return False
            continue

        plane_boundary = (-tolerance - start_distance)/distance_delta

        # Carry out the clipping by adjusting the segment's parameter interval [t_enter, t_exit]
        if distance_delta > 0.0:
            t_enter = max(t_enter, plane_boundary)
        else:
            t_exit = min(t_exit, plane_boundary)

        # Test to see if the interval is non-empty
        if t_enter > t_exit:
            return False

    # Vector intersects the pyramid
    return True

##############################################################################################################


def rotatePoint(origin, point, angle):
    """
    Rotate a point counterclockwise by a given angle around a given origin.

    The angle should be given in radians.

    Source: http://stackoverflow.com/questions/34372480/rotate-point-about-another-point-in-degrees-python

    Arguments:
        origin: [tuple of floats] (x, y) pair of Cartesian coordinates of the origin
        point: [tuple of floats] (x, y) pair of Cartesian coordinates of the point
        angle: [float] angle of rotation in radians

    Return:
        (qx, qy): [tuple of floats] Cartesian coordinates of the rotated point
    """

    ox, oy = origin
    px, py = point

    qx = ox + np.cos(angle)*(px - ox) - np.sin(angle)*(py - oy)
    qy = oy + np.sin(angle)*(px - ox) + np.cos(angle)*(py - oy)

    return qx, qy


def cartesianToPolar(x, y, z):
    """ Converts 3D cartesian coordinates to polar coordinates. 

    Arguments:
        x: [float] Px coordinate.
        y: [float] Py coordinate.
        z: [float] Pz coordinate.

    Return:
        (theta, phi): [float] Polar angles in radians (inclination, azimuth).

    """

    # Rounding can push the z component of a unit vector just outside [-1, 1] for points near the
    #   poles, which would make arccos return NaN
    theta = np.arccos(np.clip(z, -1.0, 1.0))
    phi = np.arctan2(y, x)

    return theta, phi



def polarToCartesian(theta, phi):
    """ Converts 3D spherical coordinates to 3D cartesian coordinates. 

    Arguments:
        theta: [float] Longitude in radians.
        phi: [float] Latitude in radians.

    Return:
        (x, y, z): [tuple of floats] Coordinates of the point in 3D cartesian coordinates.
    """


    x = np.sin(phi)*np.cos(theta)
    y = np.sin(phi)*np.sin(theta)
    z = np.cos(phi)

    return x, y, z


def isAngleBetween(left, ang, right):
    """ Checks if ang is between the angle on the left and right. 
    
    Arguments:
        left: [float] Left (counter-clockwise) angle (radians).
        ang: [float] Angle to check (radians),
        right: [float] Right (clockwise) angle (radiant).

    Return:
        [bool] True if the angle is in between, false otherwise.
    """

    if right - left < 0:
        right = right - left + 2*np.pi
    else:
        right = right - left


    if ang - left < 0:
        ang = ang - left + 2*np.pi
    else:
        ang = ang - left


    return ang < right



@np.vectorize
def sphericalPointFromHeadingAndDistance(ra1, dec1, heading, distance):
    """ Given RA and Dec, a heading and angular distance, compute coordinates of the point.

    Arguments:
        ra1: [float] Right Ascension (deg).
        dec1: [float] Declination (deg).
        heading: [float] Heading +E of due N in degrees (deg).
        distance: [float] Distance (deg).

    Return:
        ra, dec: [float] Coordinates of the new point (deg)

    """

    ra1 = np.radians(ra1)
    dec1 = np.radians(dec1)
    heading = np.radians(heading)
    distance = np.radians(distance)

    # Compute the new declination
    dec = np.arcsin(np.sin(dec1)*np.cos(distance) + np.cos(dec1)*np.sin(distance)*np.cos(heading))

    # Compute the new RA
    dra = np.arctan2(np.sin(heading)*np.sin(distance)*np.cos(dec1), np.cos(distance) \
        - np.sin(dec1)*np.sin(dec))
    ra = (ra1 - dra + np.pi)%(2*np.pi) - np.pi


    return np.degrees(ra)%360, np.degrees(dec)
    


def RMSD(x, weights=None):
    """ Root-mean-square deviation of measurements vs. model. 
    
    Arguments:
        x: [ndarray] An array of model and measurement differences.

    Return:
        [float] RMSD
    """

    if isinstance(x, list):
        x = np.array(x)

    if weights is None:
        weights = np.ones_like(x)

    return np.sqrt(np.sum(weights*x**2)/np.sum(weights))


### 3D functions ###
##############################################################################################################

def sphericalToCartesian(r, theta, phi):
    """ Convert spherical coordinates to cartesian coordinates. 
        
    Arguments:
        r: [float] Radius
        theta: [float] Inclination in radians.
        phi: [float] Azimuth angle in radians.

    Return:
        (x, y, z): [tuple of floats] Coordinates of the point in 3D cartesian coordinates.
    """

    x = r*np.sin(theta)*np.cos(phi)
    y = r*np.sin(theta)*np.sin(phi)
    z = r*np.cos(theta)

    return x, y, z


def pointInsideConvexPolygonSphere(points, vertices):
    """
    LEGACY FUNCTION.

    Polygon must be convex
    https://math.stackexchange.com/questions/4012834/checking-that-a-point-is-in-a-spherical-polygon


    Arguments:
        points: [array] Points with dimension (npoints, 2). The two dimensions are ra and dec in degrees.
        vertices: [array] Vertices of convex polygon with dimension (nvertices, 2). The two dimensions are 
            ra and dec in degrees.
        
    Return:
        filter: [array of bool] Array of booleans on whether a given point is inside the polygon on 
            the sphere.
    """

    # Call the new function to check if the points are inside the polygon
    return sphericalPolygonCheck(vertices, points)


def sphericalPolygonArea(points):
    """ Computes the area of a spherical polygon given its vertices.

    This method uses a formula based on the surveyor's formula (or shoelace
    formula) adapted for a sphere. It is more robust than implementations
    of Girard's theorem for polygons that cross the RA=0/360 meridian.
    It requires unwrapped longitude (RA) coordinates.

    Arguments:
        points: [list of tuples or Nx2 numpy array] A list of (RA, Dec) 
            points in degrees for the polygon vertices. RA coordinates must be
            "unwrapped" (i.e., continuous and not confined to 0-360).

    Return:
        [float] The area of the polygon in square degrees.

    """

    # A polygon must have at least 3 vertices.
    if len(points) < 3:
        return 0.0

    # Convert points to radians
    points_rad = np.radians(points)
    
    # Extract unwrapped RA and Dec from the input points
    ra_rad = points_rad[:, 0]
    dec_rad = points_rad[:, 1]
    
    # We use the spherical adaptation of the surveyor's formula.
    # It calculates the signed area by summing the areas of trapezoids 
    # formed by each polygon segment and lines of longitude.
    # Area = sum[ (ra_{i+1} - ra_i)*(sin(dec_{i+1}) + sin(dec_i))/2 ]
    
    # To ensure the polygon is closed, we calculate the sum over the segments
    # by pairing each vertex with the next, wrapping around at the end.
    i = np.arange(len(ra_rad))
    i_next = (i + 1) % len(ra_rad)

    # Calculate the difference in RA for each segment
    delta_ra = ra_rad[i_next] - ra_rad[i]

    # Sum of sines of declination for each segment
    sum_sin_dec = np.sin(dec_rad[i_next]) + np.sin(dec_rad[i])

    # Sum the signed areas of the trapezoids
    total_area_rad = np.sum(delta_ra*sum_sin_dec)/2.0

    # The result is in steradians. Take the absolute value and convert to square degrees.
    area_sq_deg = np.abs(total_area_rad*np.degrees(1)**2)

    return area_sq_deg


##############################################################################################################

def histogramEdgesEqualDataNumber(x, nbins):
    """ Given the data, divide the histogram edges in such a way that every bin has the same number of
        data points. 

        Source: https://stackoverflow.com/questions/37649342/matplotlib-how-to-make-a-histogram-with-bins-of-equal-area/37667480

    Arguments:
        x: [list] Input data.
        nbins: [int] Number of bins.

    """

    npt = len(x)
    return np.interp(np.linspace(0, npt, nbins + 1), np.arange(npt), np.sort(x))


def histogramEdgesDataNumber(x, points_per_bin):
    """ Given the data, divides the histogram edges in such a way that every bin contains at least a
    minimum number of points
    
    Arguments:
        x: [list] Input data.
        points_per_bin: [int] Number of point per bin
    """
    
    nbins = len(x)//points_per_bin
    return histogramEdgesEqualDataNumber(x, nbins)

#########


def twoDGaussian(params, amplitude, xo, yo, sigma_x, sigma_y, theta, offset):
    """ Defines a 2D Gaussian distribution. 
    
    Arguments:
        params: [tuple of floats] 
            - (x, y) independent variables, 
            - saturation: [int] Value at which saturation occurs
        amplitude: [float] amplitude of the PSF
        xo: [float] PSF center, X component
        yo: [float] PSF center, Y component
        sigma_x: [float] standard deviation X component
        sigma_y: [float] standard deviation Y component
        theta: [float] PSF rotation in radians
        offset: [float] PSF offset from the 0 (i.e. the "elevation" of the PSF)

    Return:
        g: [ndarray] values of the given Gaussian at (x, y) coordinates

    """

    x, y, saturation = params

    if isinstance(saturation, np.ndarray):
        saturation = saturation[0, 0]
    
    xo = float(xo)
    yo = float(yo)
    amplitude = abs(amplitude)
    sigma_x = abs(sigma_x)
    sigma_y = abs(sigma_y)

    a = (np.cos(theta)**2)/(2*sigma_x**2) + (np.sin(theta)**2)/(2*sigma_y**2)
    b = -(np.sin(2*theta))/(4*sigma_x**2) + (np.sin(2*theta))/(4*sigma_y**2)
    c = (np.sin(theta)**2)/(2*sigma_x**2) + (np.cos(theta)**2)/(2*sigma_y**2)
    g = offset + amplitude*np.exp(-(a*((x - xo)**2) + 2*b*(x - xo)*(y - yo) + c*((y - yo)**2)))

    # Limit values to saturation level
    g[g > saturation] = saturation

    return g.ravel()



def rollingAverage2d(x, y, x_window):
    """
    Rolling average where the window is on the x axis rather than index
    
    Arguments:
        x: [list or ndarray] sorted x values
        y: [list or ndarray] y values corresponding to x
        x_window: [float]
        
    Returns:
        output_x: [list]
        output_y: [list]
    """
    assert len(x) == len(y)
    cum_y = np.cumsum(np.insert(y, 0, 0))
    output_y = []
    output_x = []
    j = 0
    for i in range(len(y)):
        for j in range(j, len(y)):
            if x_window >= x[j] - x[i]:
                output_y.append((cum_y[j + 1] - cum_y[i])/(j + 1 - i))
                output_x.append((x[j] + x[i])/2)
            if j > i and (j == len(x) - 1 or (x[j + 1] - x[i] > x_window and x[j] - x[i + 1] < x[j + 1] - x[i])):
                break

    return output_x, output_y



def weightedMedian(coordinates, weights):
    """ Compute the weighted median of the given coordinates.

    Arguments:
        coordinates: [list] List of numeric values.
        weights: [list] List of corresponding weights.

    Returns:
        [float] Weighted median of the coordinates.
    """

    # Combine coordinates and weights, and sort by coordinate value.
    sorted_pairs = sorted(zip(coordinates, weights), key=lambda x: x[0])
    total_weight = sum(weights)
    cumulative_weight = 0

    for coord, w in sorted_pairs:

        cumulative_weight += w

        if cumulative_weight >= total_weight/2:

            return coord
        
    # Fallback: return the last coordinate if the cumulative threshold is not reached
    return sorted_pairs[-1][0]


def dimHypot(t1, t2):
    """ 
    Compute the cartesian difference between vectors in an arbitrary number of dimensions

    Arguments:
        t1: [tuple] of a vector
        t2: [tuple] of a vector

    Returns:
        [float] Euclidean difference between vectors or scalars

    """

    t1 = (t1, 0) if type(t1) == int else t1
    t2 = (t2, 0) if type(t2) == int else t2

    if len(t1) != len(t2):
        raise ValueError("Unable to compute cartesian difference between vectors with different dimensions")
        return None

    a = 0
    for c1, c2 in zip(t1, t2):
        a += (c1 - c2) ** 2

    return np.sqrt(a)



##############################################################################################################
# TESTS
# (work in progress)
##############################################################################################################

def testDimHypot():


    test_list = [[1, 2,
                                        1.0],
                 [(1, 1), (4, 5),
                                            5],
                 [(1, 2, 3, 4), (5, 6, 7, 8),
                                            8],
                 [(-1, -2, -3, -4), (-5, -6, -7, -8),
                                            8],
                 [(-1, -2, -3), (-5, -6, -7, -8),
                    "ValueError('Unable to compute cartesian difference between vectors with different dimensions')"]]

    for t1, t2, res in test_list:
        try:
            test_res = dimHypot(t1, t2)
        except Exception as e:
            test_res = repr(e)
        if test_res != res:
            print("Test failure: t1:{}, t2:{}, did not give {}, returned {}"
                                                    .format(t1, t2, res, test_res))


            return False

    return True

def testAngSeparationDeg():


    test_list =     [[[45, 45], [45, 45], 0 ],
                     # (0, -82) is a coincident pair whose spherical cosine rounds above 1, which
                     #   made the unclipped arccos return NaN. The (45, 45) case above lands on
                     #   exactly 1.0, so it passes either way and does not cover this.
                     [[0, -82], [0, -82], 0 ],
                     [[0,  90], [0,   0], 90],
                     [[45, 45], [0,   0], 60],
                     [[30, -30], [-30, 30], 82.8192]]

    for a1, a2, res in test_list:
        if round(angularSeparationDeg(a1[0], a1[1], a2[0], a2[1]), 4) != round(res,4):
            print("Test failure: ra1:{}, dec1:{}, ra2:{}, dec2:{} did not give {}, returned {}"
                            .format(a1[0], a1[1], a2[0], a2[1], res, angularSeparationDeg(a1[0], a1[1], a2[0], a2[1])))
            return False

    return True


def testPointInsideConvexPolygonSphere():

    # # Create a polygon in the sky (has to be convex)
    # perimiter_polygon = [
    #     # RA, Dec
    #     [ 46.00, 79.00],
    #     [136.00, 84.00],
    #     [216.55, 75.82],
    #     [245.85, 61.53],
    #     [319.86, 56.92],
    #     [336.00, 70.64],
    #     [0.00, 77.71],
    #     ]

    perimiter_polygon = [
    (0.55, 36.68),
    (347.46, 43.15),
    (331.99, 45.77),
    (315.97, 44.23),
    (301.11, 38.12),
    (283.91, 59.51),
    (239.95, 68.72),
    (195.93, 59.46),
    (178.34, 38.02),
    (163.94, 43.93),
    (148.00, 45.49),
    (132.59, 42.86),
    (119.58, 36.30),
    (99.46, 56.19),
    (60.00, 64.18),
    (20.60, 56.25),
    (0.55, 36.68),
]
    
    perimiter_polygon = np.array(perimiter_polygon)

    # test_points = [
    #     # RA, Dec
    #     [47.11, 83.83], # Inside
    #     [50.23, 74.42], # Outside
    #     [255.01, 77.33], # Inside
    #     [185.01, 69.45], # Outside
    #     [316.75, 64.33] # Outside
    # ]

    # test_points = np.array(test_points)

    # Sample test points between 0 and 360 degrees in RA and 0 - 90 Declination
    ra_samples = np.linspace(0, 360, 40)
    dec_samples = np.linspace(np.min(perimiter_polygon[:, 1]), 90, 20)
    test_points = np.array(np.meshgrid(ra_samples, dec_samples)).T.reshape(-1, 2)


    # Sort the vertices by RA
    #perimiter_polygon = perimiter_polygon[np.argsort(perimiter_polygon[:, 0])][::-1]

    # # Sort the perimiter by Dec
    # perimiter_polygon = perimiter_polygon[np.argsort(perimiter_polygon[:, 1])]


    # Compute the points that are inside the polygon
    inside = pointInsideConvexPolygonSphere(test_points, perimiter_polygon)

    # Make the plot in polar coordiantes
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, polar=True)

    # Plot the test points
    test_points = np.array(test_points)
    ax.scatter(np.radians(test_points[:, 0]), np.radians(90 - test_points[:, 1]), c='k')

    # Mark the points inside the polygon with an empry green circle
    ax.scatter(np.radians(test_points[inside, 0]), np.radians(90 - test_points[inside, 1]), edgecolors='g', facecolors='none', s=100, label='Inside')

    # Add the first point to close the polygon
    ra_dec = np.vstack((perimiter_polygon, perimiter_polygon[0]))

    # Plot the perimeter of the polygon as a continours curve
    plt.plot(np.radians(ra_dec[:, 0]), np.radians(90 - ra_dec[:, 1]), 'k-')

    # Mark the vertices of the polygon with numbers
    for i in range(len(perimiter_polygon)):
        ax.text(np.radians(perimiter_polygon[i, 0]), np.radians(90 - perimiter_polygon[i, 1]), str(i), fontsize=12)

    plt.legend()
    

    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)

    plt.show()


def tests():

    function_to_test = [["dimHypot", testDimHypot()],
                         ["angSeparationDeg", testAngSeparationDeg()],
                         ["pointInsideConvexPolygonSphere", testPointInsideConvexPolygonSphere()]]

    for func_name, func in function_to_test:
        if func:
            print("Test of {} successful".format(func_name))
        else:
            print("Test failed")



if __name__ == "__main__":

    # Run the tests
    tests()
