""" The Occam-Bayes lens: a lens model which takes only as much distortion as the stars ask for.

The distortion types of the platepar have a fixed number of coefficients, all of them free, so the operator
has to choose the one which suits the lens and the number of stars: with too few coefficients the fit misses
the lens, with too many it follows the errors of the stars, and it is worst where there are no stars.

The Occam-Bayes lens has all the terms that a lens may need, and all but the first radial one are pulled
towards zero. How strongly is not set by hand. The terms are in three groups (higher orders of the radial
distortion, non-radial distortion, tilt of the sensor), and each group has one width: how far from zero its
terms are expected to be. The widths are those for which the measured stars are the most probable (they
maximise the evidence, MacKay 1992, "Bayesian interpolation", Neural Computation 4, 415). A wide group follows
the stars better, but it spreads its probability over more lenses, so a group gets only as wide as the stars
demand. This is Occam's razor, and that penalty is known as the Occam factor.

The model, for a star in the direction v (east, north, up) which is seen at the pixel p:

    theta, phi    angle of v from the optical axis, and its direction around the axis on the image
    r             radius on the image, in one of two forms with Q(x) = x + a_1*x^3 + a_2*x^5 + ... + a_5*x^11:
                      sky side      r/(f*theta_n) = Q(theta/theta_n)
                      image side    theta/theta_n = Q(r/(f*theta_n))
    z = r*(cos(phi), sin(phi))
    p = centre + tilt(z + nonradial(z))

    f is the focal length and theta_n the angle at the corner of the image. The non-radial terms are all
    monomials of the second and third degree in the two coordinates of z, and the two linear terms which are
    neither a change of scale nor a roll. The tilt is that of a sensor which is not perpendicular to the
    optical axis.

The sky side form is the polynomial of Kannala and Brandt 2006, "A generic camera model and calibration method
for conventional, wide-angle, and fish-eye lenses", IEEE TPAMI 28, 1335. A strongly distorted lens needs few
terms in one of the two forms and many in the other, so both are fitted and the one with the higher evidence
is kept. The errors of the stars follow a Student-t distribution, so a star which was paired with the wrong
catalog star gets little weight.

Three things cannot be told by a handful of stars, and they start from what is usual: the widths, the error of
the stars and the form of the radius (usualWidths, USUAL_STAR_ERROR and SKY_SIDE_PREFERENCE). With more stars
they hardly matter.

There is one map for both directions, sky to image and image to sky. It is saved as an ordinary radial7-odd
platepar (lensToPlatepar), so nothing that reads platepars has to know about it.
"""

from __future__ import print_function, division, absolute_import

import copy

import numpy as np
import scipy.optimize

from RMS.Astrometry.ApplyAstrometry import raDecToXYPP, xyToRaDecPP
from RMS.Astrometry.Conversions import trueRaDec2ApparentAltAz
from RMS.Astrometry.CyFunctions import applyAberration, refractionScale
from RMS.Formats.Platepar import PointingOffsets, _raDecToUnitVectors, getCatalogStarsImagePositions, \
    getPairedStarsSkyPositions, offsetsJacobian, rotationOffsets
from RMS.Math import angularSeparationDeg


# Number of the radial coefficients a_1, a_2, ... (of the orders 3, 5, ... of the radius)
N_RADIAL = 5

# Degrees of the non-radial terms: the two linear ones, and the monomials x^2, x*y, y^2, x^3, x^2*y, x*y^2,
#   y^3 of the shift in x and then in y
NONRADIAL_DEGREES = np.array([1, 1] + 2*[2, 2, 2, 3, 3, 3, 3])

# Places of the parameters: rotation vector (radians), logarithm of the focal length (px per radian), centre
#   (fraction of the half diagonal of the image), radial coefficients, non-radial coefficients, tilt of the
#   sensor (radians)
ROTATION = slice(0, 3)
LOG_FOCAL = 3
CENTRE = slice(4, 6)
RADIAL = slice(6, 6 + N_RADIAL)
NONRADIAL = slice(RADIAL.stop, RADIAL.stop + len(NONRADIAL_DEGREES))
TILT = slice(NONRADIAL.stop, NONRADIAL.stop + 2)
N_PARAMS = TILT.stop

# The groups of terms which are pulled towards zero: their places, the expected size of each term relative to
#   the width of the group (the higher the order, the smaller), and the width at the start of the fit. a_1 is
#   not in them, as every lens has it
GROUPS = [
    (slice(RADIAL.start + 1, RADIAL.stop), 0.3**(np.arange(N_RADIAL - 1)/2.0), 1e-2),
    (NONRADIAL, 0.3**((NONRADIAL_DEGREES - 1)/2.0), 1e-3),
    (TILT, np.ones(2), 1e-2)]

# For how many terms of its group the usual width counts (see usualWidths). With a handful of stars, or with
#   all of them on one side of the image, the widths would often shrink to nothing, and the lens would be too
#   simple where there are no stars
USUAL_WIDTH_WEIGHT = 1

# Expected distance of the centre of the lens from the centre of the image (fraction of the half diagonal)
CENTRE_WIDTH = 0.05

# Degrees of freedom of the Student-t distribution of the errors of the stars
STUDENT_NU = 5.0

# Smallest error of the stars which the start of the fit may assume (px)
MIN_START_ERROR = 0.5

# Usual error of a measured star (px), and for how many measurements it counts. A lens can pass through a
#   handful of stars whatever their error is, so they seem to have none. If the stars show a larger error than
#   the usual one, theirs is taken
USUAL_STAR_ERROR = 0.3
USUAL_ERROR_WEIGHT = 4

# How much the sky side form of the radius is preferred (difference of the logarithm of the evidence). It
#   suits most wide-angle lenses, and with a handful of stars both forms are about as probable
SKY_SIDE_PREFERENCE = 2.0

# Largest error of the stars (fraction of the half diagonal of the image, 7 px at 1280x720). With a larger one
#   they are not paired with the right catalog stars
MAX_STAR_ERROR = 0.01

# The same if the stars leave the lens uncertain (2.2 px at 1280x720). Many stars may all be measured badly,
#   but if a few have large errors, one of them is probably paired wrongly
MAX_STAR_ERROR_UNCERTAIN = 0.003

# The lens is uncertain if the median of its uncertainty over the image is larger than this (fraction of the
#   half diagonal, 0.7 px at 1280x720)
MAX_UNCERTAINTY = 0.001

# Stars which are enough also for a camera with its optical centre far from the middle of the image
ENOUGH_STARS = 20

# The fit of the widths stops when the logarithm of the evidence changes by less than this, or after this many
#   iterations
EVIDENCE_TOLERANCE = 1e-3
MAX_ITERATIONS = 40

# Limit of the evaluations in one fit of the parameters. It takes less than 40 unless the stars make no sense
MAX_EVALUATIONS = 100

# Largest angle from the optical axis at which a camera sees the sky (radians), the horizon of an all-sky one
MAX_ANGLE = np.radians(90.0)

# The polynomial of the radius is used up to this argument (it is about 1 at the corner of the image)
MAX_ARGUMENT = 10.0

# Step of the derivatives of the lens. All parameters are angles or fractions, so it is about 1e-3 px
DERIVATIVE_STEP = 1e-6

# Number of the points along the longer side of the image at which the platepar is fitted to the lens
GRID_POINTS = 48

# How closely a radial7-odd platepar follows the lens of an ordinary camera (px)
PLATEPAR_ERROR = 0.2


class OccamLensError(ValueError):
    """ The lens could not be fitted to the stars. """


def oddPolynomial(x, coeffs):
    """ The polynomial Q(x) = x + a_1*x^3 + a_2*x^5 + ... of the radius, and its derivative.

    Arguments:
        x: [ndarray] Arguments.
        coeffs: [ndarray] Coefficients a_1, a_2, ... along the last axis.

    Return:
        (value, slope): [tuple of ndarrays] Q(x) and Q'(x).
    """

    # Horner's scheme in x^2
    x2 = x*x
    value, slope = 0.0, 0.0
    for k in reversed(range(N_RADIAL)):
        value = value*x2 + coeffs[..., k]
        slope = slope*x2 + (2*k + 3)*coeffs[..., k]

    return x + value*x2*x, 1.0 + slope*x2


def oddPolynomialLimit(coeffs):
    """ The argument up to which the polynomial of the radius increases from zero, so that it has an inverse.

    Arguments:
        coeffs: [ndarray] Coefficients a_1, a_2, ... along the last axis.

    Return:
        [ndarray] The first maximum of the polynomial, MAX_ARGUMENT if there is none before it.
    """

    # The derivative is 1 + 3*a_1*x^2 + 5*a_2*x^4 + ..., so its zeros are those of a polynomial in 1/x^2 whose
    #   leading coefficient is 1: they are the eigenvalues of its companion matrix
    companion = np.zeros(coeffs.shape + (N_RADIAL,))
    companion[..., 0, :] = -(2*np.arange(N_RADIAL) + 3)*coeffs
    companion[..., np.arange(1, N_RADIAL), np.arange(N_RADIAL - 1)] = 1.0
    zeros = np.linalg.eigvals(companion)

    # The smallest x is the largest real 1/x^2
    is_real = np.abs(zeros.imag) <= 1e-9*np.abs(zeros)
    largest = np.max(np.where(is_real, zeros.real, 0.0), axis=-1)

    return 1.0/np.sqrt(np.maximum(largest, 1.0/MAX_ARGUMENT**2))


def invertOddPolynomial(y, coeffs):
    """ The inverse of the polynomial of the radius, between zero and its first maximum.

    Arguments:
        y: [ndarray] Values of the polynomial (not negative).
        coeffs: [ndarray] Coefficients a_1, a_2, ... along the last axis.

    Return:
        [ndarray] The arguments x at which Q(x) = y, or that of the first maximum for values which the
            polynomial does not reach.
    """

    # Newton's method, with bisection wherever it leaves the interval in which the solution is
    limit = oddPolynomialLimit(coeffs)
    low, high = np.zeros_like(y), np.broadcast_to(limit, np.broadcast(y, limit).shape)
    x = np.minimum(y, high)
    for _ in range(100):

        value, slope = oddPolynomial(x, coeffs)
        low, high = np.where(value < y, x, low), np.where(value < y, high, x)
        with np.errstate(divide='ignore', invalid='ignore'):
            x_new = x - (value - y)/slope
        x_new = np.where((x_new >= low) & (x_new <= high), x_new, (low + high)/2.0)

        converged = np.all(np.abs(x_new - x) <= 1e-14*np.maximum(1.0, x))
        x = x_new
        if converged:
            break

    return x


def rotateVectors(vectors, turn):
    """ Rotate vectors by a rotation vector (Rodrigues' formula).

    Arguments:
        vectors: [ndarray] Vectors in rows.
        turn: [ndarray] Rotation vector (radians) along the last axis.

    Return:
        [ndarray] Rotated vectors in rows.
    """

    angle = np.sqrt(np.sum(turn**2, axis=-1, keepdims=True))
    cross = np.cross(turn, vectors)

    return vectors + np.sinc(angle/np.pi)*cross + 0.5*np.sinc(angle/(2*np.pi))**2*np.cross(turn, cross)


def starWeights(residuals, sigma):
    """ The weights of the stars for a Student-t distribution of their errors, small for those which are far
        off.

    Arguments:
        residuals: [ndarray] Residuals of the stars (px) in rows.
        sigma: [float] Error of the stars (px).

    Return:
        [ndarray] Weight of every star.
    """

    return (STUDENT_NU + 2)/(STUDENT_NU + np.sum(residuals**2, axis=1)/sigma**2)


def usualWidths(theta_n):
    """ The usual widths of the groups of terms (see GROUPS) in the lenses of cameras. They only have to be of
        the right order.

        A lens with a wider field has more radial distortion, and its usual width is that of the classical
        projections. In the orthographic one the radius is sin(theta) = theta - theta^3/6 + theta^5/120 - ...
        so the first of the four terms of the group is theta_n^4/120, the others are much smaller, and their
        rms is theta_n^4/240. It is the same in the stereographic one, less in the equisolid one and more in
        the rectilinear one. The smallest width, which is for narrow fields, and the widths of the other
        groups are those of the lenses of the GMN cameras.

    Arguments:
        theta_n: [float] Angle at the corner of the image (radians).

    Return:
        [ndarray] Usual widths of the radial terms, of the non-radial ones and of the tilt.
    """

    return np.array([np.hypot(theta_n**4/240, 2e-3), 1e-4, 1e-3])


class OccamLens(object):
    """ The lens of a camera and its pointing, fitted to the directions of stars and their pixels (see the
        description of the module). """

    def __init__(self, x_res, y_res, sky_side):
        """ A lens before the fit.

        Arguments:
            x_res: [int] Image width (px).
            y_res: [int] Image height (px).
            sky_side: [bool] The radius is a polynomial of the angle from the optical axis if True, the angle
                is a polynomial of the radius if False.
        """

        self.image_centre = np.array([x_res/2.0, y_res/2.0])
        self.half_diagonal = np.hypot(x_res, y_res)/2.0
        self.sky_side = sky_side

        # Rotation from the axes of the horizon (east, north, up) to those of the camera (x and y of the
        #   image, optical axis). The rotation vector of the parameters turns the camera from there
        self.rotation = np.eye(3)
        self.params = np.zeros(N_PARAMS)

        # The angle at the corner of the image (radians)
        self.theta_n = np.pi/2

        # Results of the fit: the number of stars, the logarithm of the evidence, the covariance of the
        #   parameters, the error of the stars (px) and how many of the parameters they determine
        self.n_stars = 0
        self.evidence = -np.inf
        self.covariance = None
        self.sigma = None
        self.n_effective = None

        # How far the platepar made from the lens is from it at the points of imageGrid, along an axis of the
        #   image (px)
        self.platepar_error = 0.0

    def __str__(self):
        """ The result of the fit in a few words.

        Return:
            [str] Number of stars and uncertainty of the lens, as the platepar has it.
        """

        uncertainty = self.plateparUncertainty()
        text = "Occam-Bayes lens fitted to {:d} stars. Its 1-sigma uncertainty is {:.2f} px (median over " \
            "the image) and {:.2f} px at the worst point".format(self.n_stars, np.median(uncertainty),
                                                                 np.max(uncertainty))

        if self.needsMoreStars():
            text += ": too few stars for this camera, pair more"

        return text

    def _nonradial(self, x, y, coeffs):
        """ The shift of the non-radial terms.

        Arguments:
            x: [ndarray] X coordinates from the centre of the lens (half diagonals).
            y: [ndarray] Y coordinates.
            coeffs: [ndarray] Non-radial coefficients along the last axis.

        Return:
            (dx, dy): [tuple of ndarrays] Shifts (half diagonals).
        """

        # The linear terms are the stretch along the axes and along the diagonals of the image
        monomials = np.stack([x*x, x*y, y*y, x*x*x, x*x*y, x*y*y, y*y*y], axis=-1)
        dx = coeffs[..., 0]*x + coeffs[..., 1]*y + np.sum(coeffs[..., 2:9]*monomials, axis=-1)
        dy = coeffs[..., 1]*x - coeffs[..., 0]*y + np.sum(coeffs[..., 9:16]*monomials, axis=-1)

        return dx, dy

    def project(self, vectors, params=None):
        """ Project directions on the image.

        Arguments:
            vectors: [ndarray] Directions, unit vectors (east, north, up) in rows.

        Keyword arguments:
            params: [ndarray] Parameters to use instead of those of the lens, or several sets of them in rows,
                which are all projected at once.

        Return:
            [ndarray] Image coordinates x and y (px) in rows, one table of them per set of parameters.
        """

        # Every set of parameters gets an axis for the directions
        params = np.asarray(self.params if params is None else params)[..., np.newaxis, :]

        # The directions in the axes of the camera
        directions = rotateVectors(np.dot(vectors, self.rotation.T), params[..., ROTATION])

        # The angle from the optical axis, and the radius on the image (half diagonals)
        sin_theta = np.maximum(np.hypot(directions[..., 0], directions[..., 1]), 1e-12)
        theta = np.arctan2(sin_theta, directions[..., 2])
        focal = np.exp(params[..., LOG_FOCAL])/self.half_diagonal
        if self.sky_side:
            radius = focal*self.theta_n*oddPolynomial(theta/self.theta_n, params[..., RADIAL])[0]
        else:
            radius = focal*self.theta_n*invertOddPolynomial(theta/self.theta_n, params[..., RADIAL])

        # The radial and the non-radial distortion
        x, y = radius*directions[..., 0]/sin_theta, radius*directions[..., 1]/sin_theta
        dx, dy = self._nonradial(x, y, params[..., NONRADIAL])
        x, y = x + dx, y + dy

        # The tilt of the sensor about the x and y axes of the image
        tilt_x, tilt_y = params[..., TILT.start], params[..., TILT.start + 1]
        depth = np.cos(tilt_x)*np.cos(tilt_y) + (np.sin(tilt_y)*x - np.sin(tilt_x)*np.cos(tilt_y)*y)/focal
        x, y = np.cos(tilt_x)*x/depth, (np.cos(tilt_y)*y - np.sin(tilt_x)*np.sin(tilt_y)*x)/depth

        return self.image_centre + self.half_diagonal*(params[..., CENTRE] + np.stack([x, y], axis=-1))

    def unproject(self, img_xy):
        """ The directions seen at pixels of the image, the inverse of project.

        Arguments:
            img_xy: [ndarray] Image coordinates x and y (px) in rows.

        Return:
            [ndarray] Directions, unit vectors (east, north, up) in rows.
        """

        params = self.params
        focal = np.exp(params[LOG_FOCAL])/self.half_diagonal

        # From the centre of the lens, without the tilt of the sensor
        x, y = ((np.asarray(img_xy) - self.image_centre)/self.half_diagonal - params[CENTRE]).T
        tilt_x, tilt_y = params[TILT]
        x = x/np.cos(tilt_x)
        y = (y + np.sin(tilt_x)*np.sin(tilt_y)*x)/np.cos(tilt_y)
        depth = 1.0 - (np.sin(tilt_y)*x - np.sin(tilt_x)*np.cos(tilt_y)*y)/focal
        depth /= np.cos(tilt_x)*np.cos(tilt_y)
        x, y = x/depth, y/depth

        # Without the non-radial terms, which are small and smooth
        x_radial, y_radial = x, y
        for _ in range(30):
            dx, dy = self._nonradial(x_radial, y_radial, params[NONRADIAL])
            x_radial, y_radial = x - dx, y - dy

        # The angle from the optical axis
        radius = np.maximum(np.hypot(x_radial, y_radial), 1e-12)
        argument = radius/(focal*self.theta_n)
        if self.sky_side:
            theta = self.theta_n*invertOddPolynomial(argument, params[RADIAL])
        else:
            argument = np.minimum(argument, oddPolynomialLimit(params[RADIAL]))
            theta = self.theta_n*oddPolynomial(argument, params[RADIAL])[0]

        # The directions in the axes of the camera, and then in those of the horizon
        sin_theta = np.sin(theta)
        directions = np.column_stack([sin_theta*x_radial/radius, sin_theta*y_radial/radius, np.cos(theta)])

        return directions.dot(rotateVectors(self.rotation.T, params[ROTATION]).T)

    def derivatives(self, vectors, free, params=None):
        """ Derivatives of the image coordinates by the parameters, by central differences.

        Arguments:
            vectors: [ndarray] Directions, unit vectors (east, north, up) in rows.
            free: [ndarray] The parameters (True or False for each) whose derivatives are wanted.

        Keyword arguments:
            params: [ndarray] Parameters to use instead of those of the lens.

        Return:
            [ndarray] Derivatives (px), directions x 2 x parameters.
        """

        params = self.params if params is None else params
        steps = DERIVATIVE_STEP*np.eye(N_PARAMS)[free]
        change = self.project(vectors, params + steps) - self.project(vectors, params - steps)

        return np.moveaxis(change, 0, -1)/(2*DERIVATIVE_STEP)

    def imageGrid(self):
        """ Points spread evenly over the image and the directions seen there, without the corners which a
            fisheye leaves dark.

        Return:
            (img_xy, directions): [tuple of ndarrays] Image coordinates x and y (px), and unit vectors (east,
                north, up), both in rows.
        """

        x_res, y_res = 2*self.image_centre
        step = max(x_res, y_res)/GRID_POINTS
        x, y = np.meshgrid(np.arange(step/2, x_res, step), np.arange(step/2, y_res, step))
        img_xy = np.column_stack([x.ravel(), y.ravel()])

        # Beyond the edge of a fisheye the angle may grow past the whole sphere, or not reach the pixel. The
        #   direction found there is then seen at another pixel
        directions = self.unproject(img_xy)
        seen = directions.dot(self.rotation[2]) > np.cos(MAX_ANGLE)
        seen &= np.hypot(*(self.project(directions) - img_xy).T) < PLATEPAR_ERROR

        return img_xy[seen], directions[seen]

    def uncertainty(self, vectors):
        """ How uncertain the stars leave the lens in some directions. It is too small far from all stars, and
            when the lens was fitted to a handful of stars whose errors are much larger than the usual one.

        Arguments:
            vectors: [ndarray] Directions, unit vectors (east, north, up) in rows.

        Return:
            [ndarray] The standard deviation along an axis of the image (px) of every direction.
        """

        # From the covariance of the parameters, which with few stars may not be positive in every direction
        jac = self.derivatives(vectors, np.ones(N_PARAMS, dtype=bool))
        variance = np.einsum('ijk,kl,ijl->i', jac, self.covariance, jac)/2.0

        return np.sqrt(np.maximum(variance, 0.0))

    def plateparUncertainty(self):
        """ How uncertain the lens is over the image, as the platepar has it.

        Return:
            [ndarray] The standard deviation along an axis of the image (px) at the points of imageGrid.
        """

        return np.hypot(self.uncertainty(self.imageGrid()[1]), self.platepar_error)

    def needsMoreStars(self):
        """ Whether the stars are too few for this camera, although the lens passes near them. A handful is
            enough for the usual lenses, but not if the optical centre is far from the middle of the image.
            Then the fit keeps the centre near the middle, and only the uncertainty shows it.

        Return:
            [bool] True if they are.
        """

        return bool(np.median(self.plateparUncertainty()) > MAX_UNCERTAINTY*self.half_diagonal)

    def folds(self):
        """ Whether the radius stops growing with the angle inside the image, which it does in no lens: two
            directions would be seen at the same pixel. The corners which a fisheye leaves dark do not count.

        Return:
            [bool] True if it does.
        """

        # The corner which is the farthest from the centre of the lens, as an argument of the polynomial
        corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])*self.image_centre/self.half_diagonal
        corner = np.max(np.hypot(*(corners - self.params[CENTRE]).T))
        corner /= np.exp(self.params[LOG_FOCAL])/self.half_diagonal*self.theta_n
        largest = MAX_ANGLE/self.theta_n

        # The polynomial has to grow up to the corner, or up to the largest angle which a camera sees
        limit = oddPolynomialLimit(self.params[RADIAL])
        value = oddPolynomial(limit, self.params[RADIAL])[0]
        if self.sky_side:
            return bool((limit < largest) and (value < corner))

        return bool((limit < corner) and (value < largest))

    def _startPointing(self, vectors, img_xy):
        """ Set the scale and turn the camera to the stars, without distortion.

        Arguments:
            vectors: [ndarray] Directions of the stars, unit vectors (east, north, up) in rows.
            img_xy: [ndarray] Their image coordinates (px) in rows.
        """

        # The focal length from the distances between stars, on the image and on the sky. Every star is
        #   compared to those which follow it in the list, up to 10 of them
        focals = []
        for shift in range(1, min(len(vectors), 11)):
            distance = np.linalg.norm(img_xy - np.roll(img_xy, shift, axis=0), axis=1)
            chord = np.linalg.norm(vectors - np.roll(vectors, shift, axis=0), axis=1)
            focals.append(distance[chord > 0]/chord[chord > 0])
        focals = np.concatenate(focals)
        if len(focals) == 0:
            raise ValueError("All stars are the same one")
        focal = np.median(focals)
        self.params[LOG_FOCAL] = np.log(focal)
        self.theta_n = min(self.half_diagonal/focal, np.pi/2)

        # The directions of the pixels in the axes of the camera
        x, y = (img_xy - self.image_centre).T/focal
        theta = np.maximum(np.hypot(x, y), 1e-12)
        directions = np.column_stack([np.sin(theta)*x/theta, np.sin(theta)*y/theta, np.cos(theta)])

        # The rotation (without a reflection) which takes the stars there, by least squares
        left, _, right = np.linalg.svd(directions.T.dot(vectors))
        self.rotation = (left*[1.0, 1.0, np.sign(np.linalg.det(left.dot(right)))]).dot(right)

    def _priorWeights(self, widths):
        """ The pull of every parameter towards zero.

        Arguments:
            widths: [ndarray] Width of each group of terms.

        Return:
            [ndarray] The inverse of the expected size of every parameter, 0 for a free one.
        """

        prior_weights = np.zeros(N_PARAMS)
        prior_weights[CENTRE] = 1.0/CENTRE_WIDTH
        for (places, sizes, _), width in zip(GROUPS, widths):
            prior_weights[places] = 1.0/(width*sizes)

        return prior_weights

    def _fitParameters(self, vectors, img_xy, star_weights, prior_weights, free):
        """ Move the free parameters to their most probable values, for the given weights.

        Arguments:
            vectors: [ndarray] Directions of the stars, unit vectors (east, north, up) in rows.
            img_xy: [ndarray] Their image coordinates (px) in rows.
            star_weights: [ndarray] Weight of the residuals of each star (1/px).
            prior_weights: [ndarray] Pull of every parameter towards zero (_priorWeights).
            free: [ndarray] The parameters which are fitted (True or False for each).
        """

        def allParameters(values):
            """ All parameters of the lens.

            Arguments:
                values: [ndarray] Values of the free parameters.

            Return:
                [ndarray] Values of all parameters.
            """

            params = self.params.copy()
            params[free] = values

            return params

        def residuals(values):
            """ The residuals which the fit makes small.

            Arguments:
                values: [ndarray] Values of the free parameters.

            Return:
                [ndarray] Weighted residuals of the stars (x and y of each), and then the pulls towards zero.
            """

            params = allParameters(values)
            star_residuals = (self.project(vectors, params) - img_xy)*star_weights[:, np.newaxis]

            return np.concatenate([star_residuals.ravel(), (prior_weights*params)[free]])

        def jacobian(values):
            """ The derivatives of the residuals.

            Arguments:
                values: [ndarray] Values of the free parameters.

            Return:
                [ndarray] Matrix, residuals x free parameters.
            """

            star_part = self.derivatives(vectors, free, allParameters(values))
            star_part *= star_weights[:, np.newaxis, np.newaxis]

            return np.concatenate([star_part.reshape(-1, len(values)), np.diag(prior_weights[free])])

        solution = scipy.optimize.least_squares(residuals, self.params[free], jac=jacobian, method='lm',
                                                x_scale='jac', max_nfev=MAX_EVALUATIONS)
        self.params[free] = solution.x

        # Leave the camera turned, so that the next rotation vector starts at zero
        self.rotation = rotateVectors(self.rotation.T, self.params[ROTATION]).T
        self.params[ROTATION] = 0.0

    def _fitUntilSettled(self, vectors, img_xy, prior_weights, free):
        """ Fit the free parameters until the error of the stars settles.

        The error is taken from the median of the residuals, as a few stars with a wrong pair would raise the
        mean, and they lose their weight while it falls. This is done before the widths are fitted, which
        shrink to nothing if the error is too large, and do not grow again.

        Arguments:
            vectors: [ndarray] Directions of the stars, unit vectors (east, north, up) in rows.
            img_xy: [ndarray] Their image coordinates (px) in rows.
            prior_weights: [ndarray] Pull of every parameter towards zero (_priorWeights).
            free: [ndarray] The parameters which are fitted (True or False for each).

        Return:
            (star_weights, sigma): [tuple] Weight of every star, and their error along an axis (px).
        """

        sigma = np.inf
        for _ in range(MAX_ITERATIONS):

            # The median distance is 1.2 times the error along an axis
            residuals = self.project(vectors) - img_xy
            previous = sigma
            sigma = max(np.median(np.hypot(*residuals.T))/1.2, MIN_START_ERROR)
            star_weights = starWeights(residuals, sigma)
            if sigma > 0.9*previous:
                break

            self._fitParameters(vectors, img_xy, np.sqrt(star_weights)/sigma, prior_weights, free)

        return star_weights, sigma

    def _curvature(self, vectors, residuals, sigma):
        """ The information of the stars about the parameters: the second derivatives of minus the logarithm
            of the probability of their residuals.

        Arguments:
            vectors: [ndarray] Directions of the stars, unit vectors (east, north, up) in rows.
            residuals: [ndarray] Residuals of the stars (px) in rows.
            sigma: [float] Error of the stars (px).

        Return:
            [ndarray] Matrix, parameters x parameters.
        """

        jac = self.derivatives(vectors, np.ones(N_PARAMS, dtype=bool))
        weights = starWeights(residuals, sigma)

        # With the weight of each star held, and what its change with the residual takes away
        held = (jac*np.sqrt(weights)[:, np.newaxis, np.newaxis]).reshape(-1, N_PARAMS)/sigma
        change = np.sum(residuals[:, :, np.newaxis]*jac, axis=1)*weights[:, np.newaxis]
        change *= np.sqrt(2.0/(STUDENT_NU + 2))/sigma**2

        return held.T.dot(held) - change.T.dot(change)

    def _fitWidths(self, vectors, img_xy, widths, star_weights, sigma, usual_weight):
        """ Fit the widths of the groups of terms and the error of the stars, and the lens for them.

        Arguments:
            vectors: [ndarray] Directions of the stars, unit vectors (east, north, up) in rows.
            img_xy: [ndarray] Their image coordinates (px) in rows.
            widths: [ndarray] Width of each group of terms at the start.
            star_weights: [ndarray] Weight of every star at the start.
            sigma: [float] Error of the stars (px) at the start.
            usual_weight: [float] For how many terms the usual width of each group counts.

        Return:
            (widths, star_weights, sigma): [tuple] The same after the fit.
        """

        # An evidence which was found with another weight of the usual widths is not comparable
        self.evidence = -np.inf

        usual_widths = usualWidths(self.theta_n)
        free = np.ones(N_PARAMS, dtype=bool)
        for _ in range(MAX_ITERATIONS):

            # The most probable lens for these widths
            prior_weights = self._priorWeights(widths)
            self._fitParameters(vectors, img_xy, np.sqrt(star_weights)/sigma, prior_weights, free)
            residuals = self.project(vectors) - img_xy
            dist_sq = np.sum(residuals**2, axis=1)

            # Its uncertainty, and how much of each parameter the stars determine: 1 if all of it, 0 if the
            #   parameter only follows the pull towards zero
            precision = self._curvature(vectors, residuals, sigma) + np.diag(prior_weights**2)
            self.covariance = np.linalg.inv(precision)
            determined = 1.0 - prior_weights**2*np.diag(self.covariance)
            self.sigma, self.n_effective = sigma, np.sum(determined)

            # The logarithm of the evidence (Laplace's approximation, without what does not depend on the
            #   widths, the error of the stars or the form of the radius), and that of the probability of the
            #   widths. They are found when it stops growing
            pulled = prior_weights > 0
            log_stars = -np.sum(2*np.log(sigma)
                + (STUDENT_NU + 2)/2*np.log1p(dist_sq/(STUDENT_NU*sigma**2)))
            log_prior = np.sum(np.log(prior_weights[pulled])) - 0.5*np.sum((prior_weights*self.params)**2)
            log_widths = -usual_weight*np.sum(np.log(widths) + 0.5*(usual_widths/widths)**2)
            previous = self.evidence
            self.evidence = log_stars + log_prior + log_widths - 0.5*np.linalg.slogdet(precision)[1]
            if abs(self.evidence - previous) < EVIDENCE_TOLERANCE:
                break

            # The widths which make the stars the most probable. The usual ones count as so many terms more
            size_sq = np.array([np.sum((self.params[places]/sizes)**2) for places, sizes, _ in GROUPS])
            n_terms = np.array([np.sum(determined[places]) for places, _, _ in GROUPS])
            widths = np.sqrt((np.maximum(size_sq, 1e-20) + usual_weight*usual_widths**2)
                /(np.maximum(n_terms, 1e-6) + usual_weight))

            # The error of the stars, from their residuals and the measurements which the parameters leave
            #   free. With few of these the usual error counts as well
            sum_sq, n_free = np.sum(star_weights*dist_sq), max(2*len(vectors) - self.n_effective, 0.0)
            usual_sq = (sum_sq + USUAL_ERROR_WEIGHT*USUAL_STAR_ERROR**2)/(n_free + USUAL_ERROR_WEIGHT)
            sigma = np.sqrt(max(sum_sq/max(n_free, 1.0), usual_sq))
            star_weights = starWeights(residuals, sigma)

        return widths, star_weights, sigma

    def fit(self, vectors, img_xy):
        """ Fit the lens and its pointing to the stars.

        Arguments:
            vectors: [ndarray] Directions of the stars, unit vectors (east, north, up) in rows.
            img_xy: [ndarray] Their image coordinates (px) in rows.
        """

        self.n_stars = len(vectors)

        ### START ###

        # The pointing and the scale, which give the angle at the corner of the image
        widths = np.array([group[2] for group in GROUPS])
        prior_weights = self._priorWeights(widths)
        self._startPointing(vectors, img_xy)
        free = np.zeros(N_PARAMS, dtype=bool)
        free[ROTATION] = free[LOG_FOCAL] = True
        self._fitUntilSettled(vectors, img_xy, prior_weights, free)
        self.theta_n = min(self.half_diagonal/np.exp(self.params[LOG_FOCAL]), np.pi/2)

        # Then the centre and the first radial term as well, and then all terms
        free[CENTRE] = free[RADIAL.start] = True
        self._fitUntilSettled(vectors, img_xy, prior_weights, free)
        free[:] = True
        star_weights, sigma = self._fitUntilSettled(vectors, img_xy, prior_weights, free)

        ### ###

        ### THE WIDTHS FROM THE STARS ###

        # First from the stars alone, so that the usual widths do not hold back a lens with much distortion,
        #   and then with them
        for usual_weight in (0, USUAL_WIDTH_WEIGHT):
            widths, star_weights, sigma = self._fitWidths(vectors, img_xy, widths, star_weights, sigma,
                usual_weight)

        ### ###


def fitLens(vectors, img_xy, x_res, y_res):
    """ Fit the Occam-Bayes lens to stars, with the form of the radius which makes them the most probable.
        The sky side form is kept when they do not tell.

    Arguments:
        vectors: [ndarray] Directions of the stars, unit vectors (east, north, up) in rows.
        img_xy: [ndarray] Their image coordinates (px) in rows.
        x_res: [int] Image width (px).
        y_res: [int] Image height (px).

    Return:
        [OccamLens] The fitted lens.
    """

    lenses = [OccamLens(x_res, y_res, sky_side) for sky_side in (True, False)]
    for lens in lenses:
        lens.fit(vectors, img_xy)

    # A lens which folds the sky inside the image is only taken if both do
    return max(lenses, key=lambda lens: (not lens.folds(), lens.evidence + SKY_SIDE_PREFERENCE*lens.sky_side))


def altAzToVectors(azim, elev):
    """ Unit vectors of directions in the frame of the horizon.

    Arguments:
        azim: [ndarray] Azimuth (+east of due north) (deg).
        elev: [ndarray] Elevation (deg).

    Return:
        [ndarray] Unit vectors (east, north, up) in rows.
    """

    # The azimuth grows from north (y axis) to east (x axis)
    return _raDecToUnitVectors(90.0 - azim, elev)


def starDirections(catalog_stars, jd, pp):
    """ The directions from which the light of stars arrives, as the projection of a platepar takes them: with
        the annual aberration, and the refraction if the platepar has it.

    Arguments:
        catalog_stars: [ndarray] Stars (ra, dec, mag) in rows (deg, J2000).
        jd: [float] Julian date of the image.
        pp: [Platepar] Platepar with the place of the station and the refraction setting.

    Return:
        [ndarray] Unit vectors (east, north, up) in rows.
    """

    ra, dec = np.degrees([applyAberration(ra, dec, jd) for ra, dec in np.radians(catalog_stars[:, :2])]).T

    return altAzToVectors(*trueRaDec2ApparentAltAz(ra, dec, jd, pp.lat, pp.lon, refraction=pp.refraction,
                                                   refraction_scale=refractionScale(pp.elev)))


def lensToPlatepar(lens, pp, jd):
    """ Set the pointing and the distortion of a platepar to those of a lens, as radial7-odd with the centre,
        the aspect and the asymmetry free. The forward distortion is fitted to the lens with the pointing, and
        then the reverse one.

    Arguments:
        lens: [OccamLens] Fitted lens. It keeps how far the platepar is from it, in platepar_error.
        pp: [Platepar] Platepar of the camera, changed in place.
        jd: [float] Julian date of the image to which the lens was fitted.
    """

    # The platepar cannot follow the lens exactly. It has to do it where the stars determine the lens, rather
    #   than where the lens itself is uncertain
    img_xy, directions = lens.imageGrid()
    if len(img_xy) == 0:
        raise ValueError("The lens does not see the sky")
    x, y = img_xy.T.copy()
    weights = 1.0/np.hypot(lens.uncertainty(directions), PLATEPAR_ERROR)

    ### START: THE POINTING AND THE SCALE OF THE LENS, WITHOUT DISTORTION ###

    pp.equal_aspect, pp.asymmetry_corr = False, True
    pp.force_distortion_centre, pp.decentering_corr = False, False
    pp.setDistortionType("radial7-odd", reset_params=True)

    # The axes of the camera of the lens, from those of the horizon to the equatorial ones and then to those
    #   of the camera of the platepar
    pointing = PointingOffsets(pp)
    axes = np.dot(np.transpose(pointing.horizontal), lens.rotation.T)
    turn_x, turn_y, roll = rotationOffsets(np.dot(pointing.frame.T, axes))
    pointing.apply(pp, [turn_x/pointing.shift_unit, turn_y/pointing.shift_unit, roll/pointing.roll_unit])
    pp.F_scale = np.radians(np.exp(lens.params[LOG_FOCAL]))
    pointing = PointingOffsets(pp)

    ### ###

    # The parameters of both fits are in pixels: the offsets of the pointing and the scale, and the distortion
    #   at the side of the image
    side = pp.X_res/2.0

    def leastSquares(residuals, start):
        """ Fit parameters by least squares.

        Arguments:
            residuals: [function] The residuals (px) for some parameters.
            start: [ndarray] The parameters at the start.

        Return:
            [ndarray] The parameters with the smallest residuals.
        """

        return scipy.optimize.least_squares(residuals, start, jac=offsetsJacobian(residuals), method='lm',
                                            x_scale='jac', max_nfev=MAX_EVALUATIONS).x

    ### FORWARD MAPPING AND POINTING ###

    def setForward(platepar, params):
        """ Set the pointing, the scale and the forward distortion of a platepar.

        Arguments:
            platepar: [Platepar] Platepar, changed in place.
            params: [ndarray] Offsets of the pointing and the scale, and forward distortion (px).
        """

        pointing.apply(platepar, params[:4])
        platepar.x_poly_fwd = params[4:]/side

    def skyResiduals(params):
        """ Differences between the directions of the platepar and those of the lens.

        Arguments:
            params: [ndarray] Parameters of setForward.

        Return:
            [ndarray] Weighted differences at the points of the image (px).
        """

        pp_copy = copy.copy(pp)
        setForward(pp_copy, params)
        _, azim, elev, _ = xyToRaDecPP(np.full(len(x), jd), x, y, None, pp_copy, extinction_correction=False,
                                       jd_time=True, precompute_pointing_corr=True, horizontal=True)
        difference = np.degrees(altAzToVectors(azim, elev) - directions)*pp.F_scale

        return (difference*weights[:, np.newaxis]).ravel()

    def withoutAsymmetry(params):
        """ The parameters of setForward for a platepar without asymmetry.

        Arguments:
            params: [ndarray] All of them but the amount and the direction of the asymmetry.

        Return:
            [ndarray] Parameters of setForward, with zeros for the asymmetry.
        """

        return np.insert(params, 7, [0.0, 0.0])

    # A fit of everything from scratch may end in a false minimum with a huge asymmetry. So the asymmetry is
    #   left out at first, and then everything is fitted from there
    params = leastSquares(lambda params: skyResiduals(withoutAsymmetry(params)), np.zeros(2 + pp.poly_length))
    params = leastSquares(skyResiduals, withoutAsymmetry(params))
    setForward(pp, params)

    # How far the platepar is from the lens
    difference = skyResiduals(params).reshape(-1, 3)/weights[:, np.newaxis]
    lens.platepar_error = np.linalg.norm(difference, axis=1)/np.sqrt(2)

    ### ###

    ### REVERSE MAPPING ###

    azim = np.degrees(np.arctan2(directions[:, 0], directions[:, 1]))%360
    elev = np.degrees(np.arcsin(np.clip(directions[:, 2], -1, 1)))

    def imageResiduals(params):
        """ Differences between the image coordinates of the platepar and those of the lens.

        Arguments:
            params: [ndarray] Reverse distortion (px).

        Return:
            [ndarray] Weighted differences at the points of the image (px).
        """

        pp_copy = copy.copy(pp)
        pp_copy.exact_reverse = False
        pp_copy.x_poly_rev = params/side
        x_pp, y_pp = raDecToXYPP(azim, elev, jd, pp_copy, horizontal=True)

        return np.concatenate([(x_pp - x)*weights, (y_pp - y)*weights])

    pp.x_poly_rev = leastSquares(imageResiduals, pp.x_poly_fwd*side)/side

    ### ###

    # The pointing in the frame of the horizon
    pp.updateRefAltAz()


def plateparError(pp, jd, img_stars, catalog_stars):
    """ How far paired stars are from where a platepar puts them, in the worse of its two directions.

    Arguments:
        pp: [Platepar] Platepar.
        jd: [float] Julian date of the image.
        img_stars: [ndarray] Image stars (x, y, intensity) in rows.
        catalog_stars: [ndarray] The catalog star (ra, dec, mag) of each of them (deg, J2000).

    Return:
        [float] Median distance of the stars (px), which does not change much with a few wrong pairs.
    """

    # The catalog stars on the image, through the reverse distortion even if the platepar does not use it
    pp_copy = copy.copy(pp)
    pp_copy.exact_reverse = False
    x, y, _ = getCatalogStarsImagePositions(catalog_stars, jd, pp_copy)
    image_error = np.hypot(x - img_stars[:, 0], y - img_stars[:, 1])

    # The image stars on the sky
    ra, dec = getPairedStarsSkyPositions(img_stars[:, 0], img_stars[:, 1], jd, pp)
    sky_error = angularSeparationDeg(ra, dec, catalog_stars[:, 0], catalog_stars[:, 1])*pp.F_scale

    return np.median(np.maximum(image_error, sky_error))


def fitAstrometryOccam(pp, jd, img_stars, catalog_stars, fit_by='fitAstrometryOccam'):
    """ Fit the pointing and the distortion of a platepar to paired stars with the Occam-Bayes lens, instead
        of with the distortion type of the platepar (Platepar.fitAstrometry). The platepar becomes a
        radial7-odd one. Its refraction setting is kept, and the fit models the annual aberration.

    Arguments:
        pp: [Platepar] Platepar with the place of the station and the size of the image. It is changed in
            place, but only if the fit succeeds. Its pointing, scale and distortion before the fit are not
            used.
        jd: [float] Julian date of the image.
        img_stars: [ndarray] Image stars (x, y, intensity) in rows.
        catalog_stars: [ndarray] The catalog star (ra, dec, mag) of each of them (deg, J2000).

    Keyword arguments:
        fit_by: [str] Short label of what made the fit, for the fit record. 'fitAstrometryOccam' by default.

    Return:
        [OccamLens] The fitted lens. OccamLensError is raised if the stars do not give one.
    """

    img_stars = np.array(img_stars, dtype=np.float64)
    catalog_stars = np.array(catalog_stars, dtype=np.float64)

    # Fit the lens, and then a copy of the platepar to it. Stars which make no sense give infinite or
    #   undefined numbers somewhere on the way
    pp_fit = copy.deepcopy(pp)
    pp_fit.aberration = True
    try:
        with np.errstate(all='ignore'):
            lens = fitLens(starDirections(catalog_stars, jd, pp), img_stars[:, :2], pp.X_res, pp.Y_res)
            lensToPlatepar(lens, pp_fit, jd)

            # Both the lens and the platepar have to pass near the stars
            errors = [lens.sigma, plateparError(pp_fit, jd, img_stars, catalog_stars)]
            max_error = MAX_STAR_ERROR_UNCERTAIN if lens.needsMoreStars() else MAX_STAR_ERROR
            solved = np.max(errors) < max_error*lens.half_diagonal
    except (ValueError, np.linalg.LinAlgError):
        solved = False
    if not solved:
        message = "The {:d} stars do not give a lens, check that they are spread over the image and paired " \
            "with the right catalog stars".format(len(img_stars))
        if len(img_stars) < ENOUGH_STARS:
            message += ". If they are, pair about {:d}".format(ENOUGH_STARS)
        raise OccamLensError(message)

    # Record the stars and the fit as Platepar.fitAstrometry does
    pp_fit.star_list = [[jd] + star.tolist() for star in np.column_stack([img_stars, catalog_stars])]
    pp_fit.auto_check_fit_refined = False
    pp_fit.auto_recalibrated = False
    pp_fit.recordFit(pointing=True, distortion=True, fit_by=fit_by)
    pp.__dict__.update(pp_fit.__dict__)

    return lens
