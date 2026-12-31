"""
This module is meant to have the whole image to 3D mesh pipeline.
You can run the whole thing or portions of it and have data be pickled.
"""
import matplotlib.pyplot as plt
import matplotlib
import cv2
import trimesh
import pickle
import visutils

from main.camutils import *
from scipy.spatial import Delaunay



def calibrate_cam_ext(pickle_f: str, imgL: str, imgR: str, checkX: int, checkY: int,
                      debug=False):
    """
    modified version of calibrate.py from Assignment 3
    modifications are the parameters added for modularity
    returns left and right Camera objects with intrinsic and extrinsic features loaded in
    """

    # load in the intrinsic camera parameters from 'calibration.pickle'
    with open(f"{pickle_f}.pickle", 'rb') as f:
        unpickled = pickle.load(f)

    print(unpickled)
    f = (unpickled['fx'] + unpickled['fy'])/2
    c = np.array([[unpickled['cx']],[unpickled['cy']]])

    # create Camera objects representing the left and right cameras
    # use the known intrinsic parameters you loaded in.
    camL = Camera(f=f,c=c,t=np.array([[0,0,0]]).T, R=makerotation(0,0,0))
    camR = Camera(f=f,c=c,t=np.array([[0,0,0]]).T, R=makerotation(0,0,0))

    # load in the left and right images and find the coordinates of
    # the chessboard corners using OpenCV
    imgL = cv2.imread(imgL, cv2.IMREAD_GRAYSCALE)
    ret, cornersL = cv2.findChessboardCorners(imgL, (checkX,checkY), None)
    pts2L = cornersL.squeeze().T

    imgR = cv2.imread(imgR, cv2.IMREAD_GRAYSCALE)
    ret, cornersR = cv2.findChessboardCorners(imgR, (checkX,checkY), None)
    pts2R = cornersR.squeeze().T

    # generate the known 3D point coordinates of points on the checkerboard in cm
    pts3 = np.zeros((3,checkY*checkX))
    yy,xx = np.meshgrid(np.arange(checkX),np.arange(checkY))
    pts3[0,:] = 2.8*xx.reshape(1,-1)
    pts3[1,:] = 2.8*yy.reshape(1,-1)


    # Now use your calibratePose function to get the extrinsic parameters
    # for the two images. You may need to experiment with the initialization
    # in order to get a good result

    params_initL = np.array([0,0,50,90,0,-90]) #
    params_initR = np.array([0,0,50,90,0,-90])
    camL = calibratePose(pts3,pts2L,camL,params_initL)
    camR = calibratePose(pts3,pts2R,camR,params_initR)

    print(camL)
    print(camR)

    if debug:
        # As a final test, triangulate the corners of the checkerboard to get back there 3D locations
        pts3r = triangulate(pts2L,camL,pts2R,camR)

        matplotlib.use("TkAgg")
        # Display the reprojected points overlayed on the images to make
        # sure they line up
        plt.rcParams['figure.figsize']=[15,15]
        pts2Lp = camL.project(pts3)
        plt.imshow(imgL)
        plt.plot(pts2Lp[0,:],pts2Lp[1,:],'bo')
        plt.plot(pts2L[0,:],pts2L[1,:],'rx')
        plt.show()

        pts2Rp = camR.project(pts3)
        plt.imshow(imgR)
        plt.plot(pts2Rp[0,:],pts2Rp[1,:],'bo')
        plt.plot(pts2R[0,:],pts2R[1,:],'rx')
        plt.show()

    return camL, camR


def loadImg(imprefix, number):
    img = cv2.imread(f"{imprefix}{number:02d}_u.png", cv2.IMREAD_GRAYSCALE)
    if img.dtype == np.uint8:  # Normalize 0-255 values of image
        img = img.astype(float) / 256.0
    return img


def decode(imprefix, start, threshold):
    """
    Written from "scratch" as the assignment4 function was mostly empty.
    Given a sequence of 20 images of a scene showing projected 10 bit gray code,
    decode the binary sequence into a decimal value in (0,1023) for each pixel.
    Mark those pixels whose code is likely to be incorrect based on the user
    provided threshold.  Images are assumed to
    be named "imageprefixN.png" where
    N is a 2 digit index (e.g., "img00.png,img01.png,img02.png...")

    Parameters
    ----------
    imprefix : str
       Image name prefix

    start : int
       Starting index

    threshold : float
       Threshold to determine if a bit is decodeable

    Returns
    -------
    code : 2D numpy.array (dtype=float)
        Array the same size as input images with entries in (0..1023)

    mask : 2D numpy.array (dtype=logical)
        Array indicating which pixels were correctly decoded based on the threshold

    """

    # We will assume a 10 bit code
    nbits = 10
    num_imgs = 20

    gray_code = None
    mask = None

    # Go through images to get info
    for b in range(nbits):
        norm = start + 2 * b
        inv = start + 2 * b + 1

        img = loadImg(imprefix, norm)  # Should convert images to greyscale + float
        inv_img = loadImg(imprefix, inv)

        if gray_code is None:
            h, w = img.shape
            gray_code = np.zeros((nbits, h, w), dtype = bool)
            mask = np.ones((h, w), dtype = int)

        # Recover correct bit from pair (lighter bit = better)
        comparisons = img > inv_img
        gray_code[b, :, :] = comparisons

        # Compute mask
        diff = np.abs(img - inv_img)
        mask &= (diff > threshold)

    # Convert gray code to binary
    bin_code = np.zeros((nbits, h, w), dtype = bool)
    bin_code[0, :, :] = gray_code[0, :, :]
    for b in range(1, nbits):
        bin_code[b, :, :] = np.bitwise_xor(bin_code[b - 1, :, :], gray_code[b, :, :])

    # Binary to decimal
    powers = 2 ** np.arange(nbits - 1, -1, -1).reshape((nbits, 1, 1))
    code = np.sum(bin_code * powers, axis = 0).astype(float)

    return code, mask


def reconstruct(imprefixL, imprefixR, clrprefixL, clrprefixR, threshold, objThresh, camL, camR, debug=False):
    """
    Written from "scratch" as the assignment function4 was mostly empty.
    Performing matching and triangulation of points on the surface using structured
    illumination. This function decodes the binary graycode patterns, matches
    pixels with corresponding codes, and triangulates the result.

    The returned arrays include 2D and 3D coordinates of only those pixels which
    were triangulated where pts3[:,i] is the 3D coordinte produced by triangulating
    pts2L[:,i] and pts2R[:,bi]

    Parameters
    ----------
    imprefixL, imprefixR : str
        Image prefixes for the coded images from the left and right camera

    clrprefixL, clrprefixR : str
        Image prefixes for the color images from the left and right camera
        i.e color_C0_

    threshold : float
        Threshold to determine if a bit is decodeable

    objThresh : float

    camL,camR : Camera
        Calibration info for the left and right cameras

    Returns
    -------
    pts2L,pts2R : 2D numpy.array (dtype=float)
        The 2D pixel coordinates of the matched pixels in the left and right
        image stored in arrays of shape 2xN

    pts3 : 2D numpy.array (dtype=float)
        Triangulated 3D coordinates stored in an array of shape 3xN

    """
    # Compute object mask
    backgroundL = cv2.imread(f"../scans/koi/grab_0/color_C0_00_u.png", cv2.IMREAD_GRAYSCALE)
    backgroundR = cv2.imread(f"../scans/koi/grab_0/color_C1_00_u.png", cv2.IMREAD_GRAYSCALE)
    foregroundL = cv2.imread(f"{clrprefixL}01_u.png", cv2.IMREAD_GRAYSCALE)
    foregroundR = cv2.imread(f"{clrprefixR}01_u.png", cv2.IMREAD_GRAYSCALE)
    print(backgroundL)
    h, w = backgroundL.shape
    OmaskL = np.ones((h,w), dtype=int)
    OmaskR = np.ones((h,w), dtype=int)
    diff = (foregroundL - backgroundL) > objThresh # Huge difference means object detected
    OmaskL = OmaskL & diff
    diff = (foregroundR - backgroundR) > objThresh # Huge difference means object detected
    OmaskR = OmaskR & diff


    # Decode the H and V coordinates for the two views
    HL, HmaskL = decode(imprefixL, 0, threshold)
    VL, VmaskL = decode(imprefixL, 20, threshold)
    HR, HmaskR = decode(imprefixR, 0, threshold)
    VR, VmaskR = decode(imprefixR, 20, threshold)

    # Construct the combined 20 bit code C = H + 1024*V and mask for each view
    CmaskL = HmaskL * VmaskL * OmaskL
    CmaskR = HmaskR * VmaskR * OmaskR
    CL = (HL + 1024 * VL) * CmaskL
    CR = (HR + 1024 * VR) * CmaskR

    im = loadImg(imprefixL, 0)
    h, w = im.shape #TODO: add color

    if debug:
        fig, axs = plt.subplots(2)
        axs[0].set_title("Decoded values (Mixed)")
        axs[0].set_axis_off()
        axs[1].set_title("Decoded mask (Mixed)")
        axs[1].set_axis_off()
        axs[0].imshow(HL+1024*VL, cmap = 'gray')
        axs[1].imshow(CmaskL, cmap = 'gray')


    # Find the indices of pixels in the left and right code image that
    # have matching codes. If there are multiple matches, just
    # choose one arbitrarily.

    m, matchL, matchR = np.intersect1d(CL, CR, return_indices = True)

    # Let CL and CR be the flattened arrays of codes for the left and right view
    # Suppose you have computed arrays of indices matchL and matchR so that
    # CL[matchL[i]] == CR[matchR[i]] for all i.  The code below gives one approach
    # to generating the corresponding pixel coordinates for the matched pixels.

    # assert((CL.flatten()[matchL]==CR.flatten()[matchR]).all()) # Debug

    xx, yy = np.meshgrid(range(w), range(h))
    xx = np.reshape(xx, (-1, 1))
    yy = np.reshape(yy, (-1, 1))
    pts2R = np.concatenate((xx[matchR], yy[matchR]), axis = 1).T
    pts2L = np.concatenate((xx[matchL], yy[matchL]), axis = 1).T

    # Now triangulate the points
    pts3 = triangulate(pts2L, camL, pts2R, camR)

    return pts2L, pts2R, pts3


def create_mesh(pts3, pts2L, pts2R, boxlimits, trithresh):
    # Mesh cleanup parameters
    # boxlimits is a np.array of shape (,6) where each pair is a bound
    # 0, 1 is -x, x, 2,3 are -y,y, etc...
    # trithresh is the longest allowed edge that can appear in the mesh. remove triangles
    # from the final mesh that have edges longer than this value
    # returns a mesh, triangle, pruned points


    # Bounding box pruning
    in_bounds = ((pts3[0, :] > boxlimits[0]) &
                 (pts3[0, :] < boxlimits[1]) &
                 (pts3[1, :] > boxlimits[2]) &
                 (pts3[1, :] < boxlimits[3]) &
                 (pts3[2, :] > boxlimits[4]) &
                 (pts3[2, :] < boxlimits[5]))

    prune3 = pts3[:, in_bounds]
    prune2L = pts2L[:, in_bounds]
    prune2R = pts2R[:, in_bounds]

    triL = Delaunay(prune2L.T)
    triangles = triL.simplices

    # Triangle pruning
    def triangle_edge_lengths(pts, tri):
        a, b, c = pts[:, tri[0]], pts[:, tri[1]], pts[:, tri[2]]
        # Length of AB, BC, CA
        return np.array([np.linalg.norm(a - b), np.linalg.norm(b - c), np.linalg.norm(c - a)])

    removeI = []
    for i in range(triangles.shape[0]):
        edges = triangle_edge_lengths(prune3, triangles[i])
        if np.max(edges) > trithresh:
            removeI.append(i)
    kept_triangles = np.delete(triangles, removeI, axis = 0)
    uniqueTri = np.unique(triangles, axis = 0)

    used = np.unique(kept_triangles)
    new_idx = {old: new for new, old in enumerate(used)}
    reindexed_triangles = np.vectorize(new_idx.get)(kept_triangles)

    # Filter points to used ones
    pts3 = prune3[:, used]
    pts2L = prune2L[:, used]
    pts2R = prune2R[:, used]
    triangles = reindexed_triangles

    meshh = trimesh.Trimesh(vertices=pts3.T,faces=triangles)
    return meshh, triangles, pts3, pts2L, pts2R


def smooth(mesh, vertices, triangles, iterations = 1, weight = 1.0):
    """
    Original function
    Mesh smoothing via vertex averaging.
    mesh: Trimesh mesh object
    vertices: (n, 3) nparray
    triangles: (m, 3) nparray
    iterations and weight self-explanatory
    returns new mesh and smoothed points (vertices)
    """

    # Build neighbor list for each vertex
    vertex_neighbors = mesh.vertex_neighbors
    #print(vertex_neighbors)

    new_vertices = vertices.copy()

    for _ in range(iterations):
        updated_vertices = new_vertices.copy()

        for i, neighbors in enumerate(vertex_neighbors):
            # i is the vertex index
            if len(neighbors) == 0:
                continue
            avg = np.mean(new_vertices[neighbors], axis = 0)
            updated_vertices[i] = (1 - weight) * new_vertices[i] + weight * avg

        new_vertices = updated_vertices

    new_mesh = trimesh.Trimesh(new_vertices, triangles)

    return new_mesh, new_vertices



if __name__ == '__main__':
    c0, c1 = calibrate_cam_ext('cam0',
                               'C:/Users/Anthony Nguyen/Downloads/CS117_FINAL/scans/koi/grab_0/color_C0_00_u.png',
                               'C:/Users/Anthony Nguyen/Downloads/CS117_FINAL/scans/koi/grab_0/color_C1_00_u.png',
                               6, 6, True)
    # %%
    pts2L, pts2R, pts3 = reconstruct(
        'C:/Users/Anthony Nguyen/Downloads/CS117_FINAL/scans/koi/grab_0/frame_C0_',
        'C:/Users/Anthony Nguyen/Downloads/CS117_FINAL/scans/koi/grab_0/frame_C1_',
        'C:/Users/Anthony Nguyen/Downloads/CS117_FINAL/scans/koi/grab_0/color_C0_',
        'C:/Users/Anthony Nguyen/Downloads/CS117_FINAL/scans/koi/grab_0/color_C1_',
        0.02, 1, c0, c1, True)
    # %%

    fig = plt.figure(figsize = (10, 5))
    ax = fig.add_subplot(1, 3, 1, projection = '3d')
    ax.plot(pts3[0, :], pts3[1, :], pts3[2, :], '.')
    ax.plot(c1.t[0], c1.t[1], c1.t[2], 'o')
    ax.plot(c0.t[0], c0.t[1], c0.t[2], 'o')
    visutils.label_axes(ax)
    plt.title('scene 3D view')

    ax = fig.add_subplot(1, 3, 2)
    ax.plot(pts3[0, :], pts3[2, :], '.')
    ax.plot(c1.t[0], c1.t[2], 'o')
    ax.plot(c0.t[0], c0.t[2], 'o')
    plt.title('XZ-view')
    plt.grid()
    plt.xlabel('x')
    plt.ylabel('z')
    ax = fig.add_subplot(1, 3, 3)
    ax.plot(pts3[0, :], pts3[1, :], '.')
    ax.plot(c1.t[0], c1.t[1], 'o')
    ax.plot(c0.t[0], c0.t[1], 'o')
    plt.title('XY-view')
    plt.grid()
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()

    # %%
    boxlimits = []
    for i in range(6):
        bound = float(input("input: "))
        boxlimits += [bound]
    boxlimits = np.array(boxlimits)

    mesh, triangles, pts3, pts2L, pts2R = create_mesh(pts3, pts2L, pts2R, boxlimits, 2)
    trimesh.repair.fill_holes(mesh)
    smoothmesh, new_verts = smooth(mesh, pts3.T, triangles, 3, 0.2)
    bytes = trimesh.exchange.ply.export_ply(smoothmesh)
    output_file = open('../grab0.ply', "wb+")
    output_file.write(bytes)
    output_file.close()

    smoothmesh.show()