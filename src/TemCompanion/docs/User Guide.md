# TemCompanion

## Table of Contents
- [Overview](#overview)
- [List of available functions](#list-of-available-functions)
- [1. Installation](#1-installation)
- [2. Usage](#2-usage)
- [3. Formats](#3-formats)
  - [3.1 Input formats](#31-input-formats)
  - [3.2 Output formats](#32-output-formats)
- [4. Descriptions of functions](#4-descriptions-of-functions)
  - [4.1 Basic functions](#41-basic-functions)
  - [4.2 Analysis functions](#42-analysis-functions)
  - [4.3 Fast Fourier transforms](#43-fast-fourier-transforms)
  - [4.4 Filter](#44-filter)
  - [4.5 Stack Operations](#45-stack-operations)
  - [4.6 Supported 4D-STEM functions](#46-supported-4d-stem-functions)
- [5. Batch Convert](#5-batch-convert)
- [6. Default settings](#6-default-settings)
- [7. Citation](#7-citation)
- [8. Change history](#8-change-history)

## Overview
[TemCompanion](https://github.com/matao1984/temcompanion) is a cross-platform GUI package for TEM and 4D-STEM data processing, visualization, and conversion. Built on ``rsciio`` and NumPy/Dask workflows, it supports common microscopy formats (including Velox EMD, TIA SER, DigitalMicrograph DM3/DM4, TIFF, MRC, HDF5-based datasets, and NumPy arrays) and provides responsive viewing for both single images and large stacks/datasets.

TemCompanion was originally developed from the [EMD converter](https://github.com/matao1984/emd-converter), which was focused on data conversion. Beyond conversion, TemCompanion now includes practical analysis tools for daily microscopy work: interactive calibration and measurement, FFT/live FFT and mask-based iFFT, line profile and radial integration, filtering (Wiener, ABS, non-linear, Butterworth, Gaussian, etc., based on [hrtem_filter](https://github.com/matao1984/hrtem_filter)), stack processing/alignment, GPA, and DPC-family reconstruction. For 4D-STEM, it provides dual real/reciprocal-space navigation, detector-based virtual imaging, region-averaged diffraction, and CoM/iCoM/dCoM/iDPC/dDPC pipelines, with export options ranging from standard image formats to scientific data containers such as ``pkl``, ``npy``, and ``hdf5``.

A full list of available functions is as follows:

## List of available functions
* Preview any image type signals. If the input file contains multiple image frames, a slider bar is added on the image to navigate.
* Rotate image: positive angles would rotate the image counterclockwise and vice versa. The image will expand upon rotation.
* Crop image: crop to any size with a GUI rectangle selection.
* Adjust vmin/vmax for display.
* Apply a color map to images.
* Add a scalebar and customize its color, location, etc.
* View and set the pixel scale.
* Measure distance and angle interactively by drawing a line on images.
* Extract line profiles interactively.
* Extract radial integration from a selectable center.
* Simple math on two images or stacks: addition, subtraction, multiplication, division, and inversion.
* Compute a fast Fourier transform directly or with a Hann window applied.
* Compute live FFT from a selected area that can be adjusted interactively.
* Apply masks on FFT and compute masked inverse FFT.
* Measure d-spacing from FFT or diffraction patterns. The spot position is fitted with a center of mass function. The angle from horizontal direction is also measured.
* Apply Wiener, ABS, non-linear, Butterworth, and Gaussian filters on HRTEM/HRSTEM images. The filter parameters can be adjusted.
* View the image information and metadata of the TEM data file.
* The processing history by TemCompanion is saved in the metadata tree under "process" entry.
* Import image series from a folder.
* Crop, rotate, flip, resampling, and export stack images.
* Reorder and delete frames of a stack.
* Align image stack with both phase cross-correlation (rigid) and optical flow (non rigid).
* Copy displayed images directly and paste to power point, etc.
* Run geometric phase analysis on HR(S)TEM images.
* Reconstruct iDPC and dDPC images from quadrant detector images or stacks (either raw A, B, C, D images or A-C, B-D images). The rotation angle can be guessed by either minimum curl or maximum contrast algorithms.

__New: 4D-STEM support__

* View and navigate the 4D data in both real space and reciprocal space
* Crop and flip data in both spaces
* Calibrate both real space and reciprocal space
* Generate virtual image from point, circle, or annular detectors with interactive and resizable ROIs
* Average diffraction patterns from selected regions in real space
* CoM, iCoM, dCoM, DPC, iDPC, and dDPC reconstruction from 4D-STEM data

TemCompanion was written by Dr. Tao Ma. The source code is published at [TemCompanion's github](https://github.com/matao1984/temcompanion). For questions, suggestions, bug reports, feature requests, etc, please send a message to [matao1984@gmail.com](mailto:matao1984@gmail.com). Also, please check the [TemCompanion's github](https://github.com/matao1984/temcompanion) for latest updates and nightly builds.



## 1. Installation
__The stand alone Win64 and MacOS ARM bundles can be downloaded from here:__
[https://github.com/matao1984/temcompanion/releases](https://github.com/matao1984/temcompanion/releases)

Written in pure Python, TemCompanion can also be installed in a Python 3 environment on any platform. For example, if using conda, run:
``conda create -n temcompanion python=3.12``

``conda activate temcompanion``

``pip install git+https://github.com/matao1984/temcompanion``

``pip`` should install TemCompanion and its dependencies automatically.

## 2. Usage
The standalone executables can be run directly. If installed through Python, type ``temcom`` in a terminal to start the program. Use **Open Images** for conventional image/stack workflows and **Open 4D-STEM** for diffraction datacubes. TemCompanion can also open supported image files via drag-and-drop onto the main window. Image-type signals are opened in separate preview windows, where processing and analysis functions are available through the menu bar and toolbar. Each preview window can be processed and saved independently.

From version 1.4.0 onward, TemCompanion supports 4D-STEM data. Load 4D datasets with **Open 4D-STEM**. Note that drag-and-drop treats files as image-type signals and is not intended for 4D-STEM loading.

TemCompanion also includes a **Batch Convert** module. Click **Batch Convert** to open it in a separate window (similar to the original ``EMD Converter`` workflow). The batch converter supports drag-and-drop, and the input set can include mixed supported formats.

## 3. Formats
### 3.1 Input formats
Currently, TemCompanion is programmed to support:

- FEI Velox format (`*.emd`)
- FEI TIA format (`*.ser`)
- Gatan DigitalMicrograph format (`*.dm3`, `*.dm4`)
- TIFF format (`*.tiff`, `*.tif`)
    - TemCompanion will try to read the pixel calibration if exists
- MRC format (`*.mrc`)
    - This should be a stack of 2d images, e.g., tomography data. If the txt metadata file exists, it will be loaded as well.
- Common image formats (`*.tiff`, `*.jpg`, `*.png`, etc)
    - TemCompanion reads these as regular images and does not preserve original calibration.
- Numpy Array Files (`*.npy`)
    - A numpy array containing only the image data. Calibration and metadata will be stored in a json file with the same file name and can be retrieved later upon loading.
- Image series
    - TemCompanion searches the folder for supported files with the same extension as the selected file. Files with matching image size are loaded into a 3D image stack.

Supported 4D-STEM data type includes:

- EMPAD (`*.xml` + `*.raw`)
    - TemCompanion will try to read the scan size. The diffraction space calibration is not stored in the xml file and needs to be set manually.
- USID (`*.hdf5`)
- Gatan DigitalMicrograph (`*.dm3`, `*.dm4`) (Experimental)
- py4DSTEM (`*.h5`, `*.hdf5`) (Experimental)
- NanoMegas ASTAR (`*.blo`)
    - The centering and distortion information is stored in metadata, but correction is not applied. The diffraction-space calibration is in cm/pixel, while inverse-space calibration must be calculated manually as: scale = R / (Lλ), where:
    - R is the original calibration in cm/pixel;
    - L is the calibrated camera length in cm;
    - λ is the electron wavelength in nm.
- Numpy Array Files (`*.npy`)
    - TemCompanion can write 4D arrays to ``.npy`` and store axes/metadata in a ``.json`` file with the same base name. When loading ``.npy``, TemCompanion tries to load that ``.json`` file. If no ``.json`` is found, only raw data is loaded.
- Pickle Files (`*.pkl`)
    - The full data dictionary including axes and metadata can be saved into a pickle file, which can be loaded back later without any information loss. Note that pickle format **DOES NOT** support lazy operations, e.g., the full data array needs to be loaded into RAM. Saving pickle files also trigger the materialization of the lazy-loaded dask arrays!

- __Lazy performance note__ Point-detector updates for virtual images/diffraction call ``dask.Array.compute()``. Besides disk I/O speed, backend format matters: EMPAD raw and NumPy ``.npy`` are often low-latency, while HDF5-based formats (USID/py4DSTEM) can be slower due to HDF5 tree access, decompression, and chunk overhead. If latency is critical, converting HDF5 datasets to ``.npy`` + ``.json`` before interactive processing can help.

- New formats can be added, given enough interests and the format is supported by ``rsciio``. A complete list of supported formats can be found [here](https://hyperspy.org/rosettasciio/supported_formats/index.html).


### 3.2 Output formats
- TIFF format
When selecting '16-bit TIFF', TemCompanion converts images to 16-bit TIFF and embeds pixel calibration when available, which can be read by Gatan DigitalMicrograph and Fiji ImageJ. Some images contain float data (for example DPC images, EDS quantification maps, and filtered images). These should be saved as '32-bit TIFF' to avoid changing data values. Note that 32-bit TIFF files may not display correctly in some system image viewers, but can be read by Gatan DigitalMicrograph and Fiji ImageJ.


- 8-bit grayscale images (TIFF, PNG, JPG)
The image data will be rescaled to 8-bit integers and saved as grayscale images. The conversion is done by pillow. The pixel calibration is not saved. A scale bar can be added if the "scale bar" option is checked in the image settings.

- Color images (TIFF, PNG, JPG)
If a colormap is applied, the image is saved in RGB format. This conversion is done by Matplotlib. The output should match the preview window. For some non-square images, padded white edges may appear and will also be saved. Resizing the preview window can sometimes reduce or remove these borders.

- Pickle format
All image data and operations are handled internally as Python dictionaries, which can be saved with ``pickle`` as ``*.pkl`` files. This format stores full dictionaries including data arrays, axes, and metadata. It is useful for saving in-progress analysis states and exchanging data with Python scripts/notebooks. This format is also available for 4D-STEM datasets.

- Universal Spectroscopy and Imaging Data (USID)
[USID](https://pycroscopy.github.io/USID/about.html) is an open, community-driven, self-describing, and standardized schema for representing imaging and spectroscopy data of any size, dimensionality, precision, instrument of origin, or modality. TemCompanion can save 4D-STEM dataset in this format as *.hdf5 files, which include the 4D data array, all axes, and metadata.

Note that the saving function only saves the displayed image. If working on an image stack, use the "Export as tiff stack" or "Save as series" in the stack functions to save all the frames.

## 4. Descriptions of functions

### 4.1 Basic functions

#### Save as:

Calls a window to save the **Current** display into supported formats. To save the entire stack, use the save functions in the stack menu.

#### Copy image to clipboard:

Take a snapshot of the **current** display to the clipboard. The snapshot can be pasted system-wide into PowerPoint, Word, etc. The output resolution follows the **current display resolution**.

#### Image settings:

Adjust display settings for images or stacks. Available options include histogram stretching, gamma correction, colormap selection, colorbar, scalebar, and scalebar style/location.

#### Crop:

Crop the image by dragging a box. Alternatively, "Manual input" button allows to define the exact cropping range.

#### Rotate:

Rotate the image by aligning the line ROI to horizontal. "Manual rotate" button opens a dialog to take an angle in degree. A positive angle will rotate the image counterclockwise; a negative angle will rotate clockwise. The rotated image will be padded with 0 and no cropping is performed.

#### Flip:

Flip the current image either horizontally or vertically.

#### Resampling:

Resample the image by a given factor. e.g., A factor of 2 will upsample a 1024x1024 image to 2048x2048; and a factor of 0.5 will downsample it to 512x512.

#### Simple math:

Perform simple math on two opened images. Supported operations are: addition, subtraction, multiplication, division, and inversion. If inversion is selected, only the signal 1 will be processed and the signal 2 will be ignored.



### 4.2 Analysis functions

#### Set scale:

Redefine the pixel calibration. The acceptable units for real space images are: m, cm, mm, um, μm, nm, pm. The units for reciprocal space images are 1/(real space unit).

#### Measure:

Draw a line ROI on the image to measure the distance and angle. The distance will be calculated with the pixel calibration. The angle is between the line and the horizontal direction. The line position and length can be changed by dragging the end points. The start point and the end point are in yellow and blue, respectively.

#### Measure angle:

Measure the angle from 3 points on the image. The angle measurement ROI can be dragged and resized freely.

#### Measure diffraction/FFT:

This function allows the quick measurement of diffraction/FFT spots by dragging the circle ROI. The peak position will be fitted with a center-of-mass (CoM) function within the circle. Then its calibrated distance to the center will be calculated and converted back to the real space distance. The diameter of the circle can be changed by dragging the resize handle.

To measure the diffraction patterns correctly, the center of the diffraction patterns needs to be defined. This can be done by clicking the "Define Center" or "Define Center with Two Points" button. The former allows to drag the circle ROI on the center spot of the diffraction pattern and then fit a CoM to define the center. The latter accepts two symmetric spots selected by the circle ROIs. The mid point of the two spots will be defined as the center.

The crosshair and fitted circles are drawn at pixel centers. Fitted coordinates
and measured distances remain in pixel-index coordinates.

#### Line profile:

Draw a line ROI on the image, and the intensity profile along the line will be extracted and plotted. The line position and length can be changed by dragging the end points. The start point and the end point are in yellow and blue, respectively. The width of the line can be changed by dragging the side handle, or clicking the "+" or "-" keys.

#### Radial integration:

Extract a radial integration profile from a center that can be defined by the circle ROI. Similar to the "Define Center" function, the center spot will be fitted with a CoM function with the circle ROI, whose diameter can be changed by dragging the side handle. The fitted circle is drawn at the selected pixel center. This function can be useful for measuring complicated diffraction patterns for polycrystalline materials.

#### Geometric phase analysis (GPA)

Geometric phase analysis (GPA) is a robust technique for calculating strain maps from high-resolution images by analyzing local phase changes that provide information about the local displacements of atomic planes. TemCompanion implements two algorithms to extract the geometric phase terms from a high-resolution TEM image: standard GPA, by Hÿtch et al [[1]](#gpa-ref-1), and adaptive GPA, by de Jong et al [[2]](#gpa-ref-2) that employs a windowed Fourier ridge method [[3]](#gpa-ref-3). The algorithm selection can be made in the setting dialog by clicking the settings button. The standard GPA is chosen by default, which runs fast and often gives reasonable enough results. The adaptive GPA runs slow, but can give smoother strain maps.

__Theory__

Geometric phase analysis (GPA) on HRTEM images is based on the concept that the local lattice displacement field $\vb*{u(r)}$ is directly correlated with the phase component of Fourier elements from lattice vectors $\vb*{g}$. By extracting the geometric phase images from at least two lattice vectors, the displacement field can be calculated as:

$$
\mqty(u_x \\ u_y) = -\dfrac{1}{2\pi}\mqty(g_{1x} & g_{1y} \\ g_{2x} & g_{2y})^{-1}\mqty(P_{g1} \\ P_{g2})
$$

where $P_{g1}, P_{g2}$ are the phase components from the lattice vector $\vb*{g_1}, \vb*{g_2}$. Then the strain matrix can be calculated as:

$$
\varepsilon = \mqty(\varepsilon_{xx} & \varepsilon_{xy} \\ \varepsilon_{yx} & \varepsilon_{yy}) = \mqty(\pdv{u_x}{x} & \pdv{u_x}{y} \\ \pdv{u_y}{x} & \pdv{u_y}{y})
$$

Combining the displacement and strain equations, we get:

$$
\varepsilon = \mqty(\varepsilon_{xx} & \varepsilon_{xy} \\ \varepsilon_{yx} & \varepsilon_{yy}) = -\dfrac{1}{2\pi}\mqty(g_{1x} & g_{1y} \\ g_{2x} & g_{2y})^{-1}\mqty(\pdv{P_{g1}}{x} & \pdv{P_{g1}}{y} \\ \pdv{P_{g2}}{x} & \pdv{P_{g2}}{y})
$$

The shear strain $\gamma$ and the rotation $\omega$ can be calculated as:

$$
\gamma = \frac{1}{2}(\varepsilon_{xy} + \varepsilon_{yx})
$$

$$
\omega = \frac{1}{2}(\varepsilon_{xy} - \varepsilon_{yx})
$$

The standard GPA extracts the phase images by centring a small mask around a strong reﬂection in the fast Fourier transform (FFT) of a lattice image and performing an inverse fast Fourier transform (iFFT). To smooth out the iFFT images and avoid the edge effect, the mask function $\tilde{M}$ is defined as:

$$
\tilde{M}(\vb{r}) =
\begin{cases}
0 & \text{if } \abs{\vb*{k_r}} > R,\\
1 & \text{if } \abs{\vb*{k_r}} < R - nR,\\
0.5[1 + \cos(\pi{\vb*{k_r}})] & \text{if } nR \leq \abs{\vb*{k_r}} \leq R.
\end{cases}
$$

where $\vb*{k_r}$ denotes the reciprocal vector from $\vb*{g}$ pointing out, $R$ is the radius of the mask, and $n$ is the edge smooth factor. The resulting Fourier filtered image is described as:

$$
H_g(\vb*{r}) = A_g(\vb*{r})\exp\{2{\pi}i\vb*{g}\cdot\vb*{r} + iP_g(\vb*{r})\}
$$

where $A_g$ is the amplitude. The phase then is retrieved as:

$$
P_g(\vb*{r}) = \text{Phase}[H_g(\vb*{r})] - 2{\pi}\vb*{g}\cdot\vb*{r}
$$

The adaptive GPA algorithm utilizes the windowed Fourier transform (WFT) and windowed Fourier ridge (WFR) techniques to retrieve the phase $P_g$ from the lattice image. WFT on an image $I(x, y)$ around the $\vb*{g}$ at $(u, v)$ is defined as:

$$
SI(u, v, \xi, \eta) = \int_{-\infty}^{\infty}\int_{-\infty}^{\infty}I(x, y)g^{*}_{u,v,\xi\eta}(x, y)dxdy
$$

A Gaussian window is used in TemCompanion, given by:

$$
g(k_x, k_y) = \frac{1}{\sigma\sqrt{\pi}}\exp{\frac{-(x-k_x)^2-(y-k_y)^2}{2\sigma^2}}
$$

The Gaussian $\sigma$ can be defined in the GPA settings. WFR is performed by iterating the pixel around $(u, v)$ and find the the $(\xi, \eta)$ that gives the highest value of $\abs{SI(u, v, \xi, \eta)}$ which is referred to as a ridge.

$$
[w_x(u,v), w_y(u,v)] = \text{arg} \underset{\xi,\eta}{\text{max}}\abs{SI(u,v,\xi,\eta)}
$$

Then the phase is given by:

$$
P(u, v) = \text{Phase}\{SI[u,v,w_x(u,v),w_y(u,v)]\} + w_x(u,v) + w_y(u,v)
$$

Since this process iterates through all the pixels inside the window, it is computationally intensive. In TemCompanion, the window size and the step for the iteration can be defined in the GPA settings.

The geometric phase obtained from both the standard and adaptive GPA algorithms is normalized into $-\pi$ to $\pi$ with discontinuity, i.e., there are abrupt changes from $\pi$ to $-\pi$ where the displacement field should be smooth and continuous. This is called ``wrapped'' phase, due to the periodic nature of the inverse trigonometric functions used to calculate the phase values. Phase jumps (e.g., $\pi$ to $-\pi$) introduce discontinuities in derivatives, creating unrealistic strain artifacts. To solve this problem without diving in complicated phase unwrapping algorithms, TemCompanion calculates the phase derivatives by creating the complex exponential equations following Hÿtch et al.:

$$
\pdv{x}\exp{iP_g(\vb*{r})} = \mathfrak{Im}[\exp{iP_g(\vb*{r})}\pdv{x}\exp{iP_g(\vb*{r})}]
$$

The $\mathfrak{Im}$ denotes the imaginary part.
While the complete strain maps can be generated from two lattice vectors, it is possible to use three primary vectors on some high-symmetric zone axes. It will be demonstrated later that using three vectors may help ``averaging'' out the directional artifacts made by iFFT. If we rewrite the displacement equation in a more general and vectorial form:

$$
\vb*{u(r)} = -\frac{1}{2\pi}\vb*{g}^{-1}\cdot P_{\vb*{r}}
$$

Left-multiply $\vb*{g}$ on both sides, we get:

$$
\vb*{g}\cdot\vb*{u(r)}=-\frac{1}{2\pi}P_{\vb*{r}}
$$

$$
\vb*{g}\cdot\frac{d\vb*{u(r)}}{d\vb*{r}}=-\frac{1}{2\pi}\cdot\frac{dP_{\vb*{r}}}{d\vb*{r}}
$$

Therefore, for each $\vb*{g}$ we can write down this linear equation:

$$
\mqty(g_{ix} \\ g_{iy})\mqty(\varepsilon_{xx} & \varepsilon_{xy} \\ \varepsilon_{yx} & \varepsilon_{yy}) = \mqty(\pdv{P_i}{x} \\ \pdv{P_i}{y})
$$

We can solve this linear equation with multiple $\vb*{g}$ vectors using the least square. In TemCompanion, when more than two $\vb*{g}$ vectors are selected, the program calls the `numpy.linalg.lstsq` module to solve the strain tensors. Note that we need at least two $\vb*{g}$ here, otherwise the system is underdetermined. On the other hand, if we do not consider the quasi-crystal systems, there can only be up to *three* independent primary $\vb*{g}$ vectors. The rest of them are the equivalent spots that will give the same results. In TemCompanion, the number of $\vb*{g}$ vectors used for GPA can be adjusted by clicking the "Add mask" and "Remove mask" buttons.

Running GPA starts with selecting reference g vectors from the FFT using the circle ROIs. By default the full image area is used to compute the reference FFT. If using a specific area as reference is desired, adjust the rectangle selector in the HRTEM image. At least two non-collinear g vectors are needed to generate strain maps, using the method described in [[1]](#gpa-ref-1). The "Refine mask" button can be used to refine the g vector positions using a CoM function. Users can add more g vectors by clicking "Add mask" button in the toolbar. When more than two g vectors are selected, the strain maps are calculated with the least square fit using the method described here [[4]](#gpa-ref-4).

Explanation of GPA parameters:

__Standard GPA__

  - _Mask radius_: Mask size used to extract the iFFT from the selected g vectors. The masks should be big enough to avoid unrealistic results. However, too big masks can also lead to unrealistic details in the strain maps.

  - _Edge smooth_: Defines the portion of the outside edge area that will be smoothed using a cosine function to avoid edge effect in iFFT

__Adaptive GPA__

  - _Window size_: The window size for the windowed Fourier ridge algorithm to extract the geometric phase. Multiple iFFTs from the window around the g vector will be extracted and the maximum values are taken for the geometric phase.
  - _Step size_: Defines the step to compute iFFT within the window. Smaller step size means more iFFTs are calculated and hence the total processing time increases.
  - _Sigma_: The sigma of a Gaussian function that is used with the Fourier window.

__Limit Display Range__

Defines the display range for the strain maps. These can be adjusted later in the image settings.

Reference:

<a id="gpa-ref-1"></a>[1] M.J. Hÿtch, E. Snoeck, R. Kilaas. Ultramicroscopy, 74 (3) (1998), 131-146, [10.1016/S0304-3991(98)00035-7](https://doi.org/10.1016/S0304-3991(98)00035-7)

<a id="gpa-ref-2"></a>[2] T.A. de Jong, T. Benschop, X. Chen, E.E. Krasovskii, M.J.A. de Dood, R.M. Tromp, et al.
Nat Commun, 13 (1) (2022), 70, [10.1038/s41467-021-27646-1](https://doi.org/10.1038/s41467-021-27646-1)

<a id="gpa-ref-3"></a>[3] K. Qian, Opt Lasers Eng, 45 (2) (2007), 304-317, [10.1016/j.optlaseng.2005.10.012](https://doi.org/10.1016/j.optlaseng.2005.10.012)

<a id="gpa-ref-4"></a>[4] Tao Ma, SoftwareX, 31 (2025) 102212. [10.1016/j.softx.2025.102212](https://doi.org/10.1016/j.softx.2025.102212)

#### Reconstruct DPC

The differential phase contrast (DPC) STEM technique, using a segmented detector, provides a practical way to retrieve the phase shift of the exit electron wave caused by a thin specimen. TemCompanion can reconstruct iDPC and dDPC images from either four quadrant images or two images of DPCx (A - C) and DPCy (B - D), using the method described by I. Lazic [[1]](#dpc-ref-1).

Given a properly acquired DPC dataset from quadrant detectors, the vectorial DPC signals can be calculated with the four quadrant images and the scan rotation offset $\theta$:

$$
\vb*{I}_{DPC} = \mqty(DPC_x \\ DPC_y) = \mqty(\cos{\theta} & -\sin{\theta} \\ \sin{\theta} & \cos{\theta})\mqty(I_A - I_C \\ I_B - I_D)
$$

The integration of the DPC signals is done in the Fourier domain as:

$$
\vb*{I}_{iDPC} = \mathcal{F}^{-1}\qty{\dfrac{\vb*{k}\cdot\mathcal{F}\qty{\vb*{I}_{DPC}}}{2{\pi}i\vb*{k}^2}} = \dfrac{k_x\cdot\mathcal{F}\qty{I_{DPCx}}+k_y\cdot\mathcal{F}\qty{I_{DPCy}}}{2{\pi}i\vb*{k}^2}
$$

The differentiated DPC image is calculated by taking the Laplacian of the vectorial DPC signals, given by:

$$
\vb*{I}_{dDPC} = \nabla\vb*{I}_{DPC}=\pdv{I_{DPCx}}{x} + \pdv{I_{DPCy}}{y}
$$

The reconstructed iDPC image needs to be properly filtered to remove the background contrast variation. In TemCompanion, a high pass filter is designed for this purpose, which can be found in the DPC reconstruction dialog as ``High pass cutoff for iDPC''. The parameter takes a number between 0-1, representing the ratio in the frequency space below which it is cut off.

The rotation offset $\theta$ is a system scan rotation preset that can vary across different TEMs and operational modes (e.g., low magnification, $\mu$P mode, different kVs, etc.). The most straightforward way to determine the $\theta$ value is by capturing a scanning image of the quadrant detector in DPC mode with the diffraction mode off, e.g., the actual probe instead of the Ronchigram appears on the viewing screen. The directions of the raw DPC signals can be inferred from the images of the quadrant detectors. Image reconstruction should occur in the image coordinates, with x representing horizontal and y representing vertical directions. The offset angle between the raw DPC signals and the image coordinates is the scan rotation offset $\theta$, measured in a positive clockwise direction.

The rotation angle is often pre-calibrated by the microscope vendor. If the angle is unknown, TemCompanion provides two estimation methods: minimum curl and maximum contrast. The minimum-curl method finds the angle that minimizes curl of the DPC vector field (assuming a conservative field). The maximum-contrast method computes iDPC images over 0-360 degrees and selects the angle that yields highest contrast. Because contrast also inverts at 180 degrees, this method generally returns two candidate angles.

Reconstruct DPC function also accepts image stacks. In this case, the reconstruction is performed for each frame. An advanced use case is to combine it with the stack alignment and integration function. This allows for the creation of fast-scanned, drift-corrected iDPC and dDPC images, which is currently not available in Velox.

Reference:

<a id="dpc-ref-1"></a>[1] I. Lazić, E.G.T. Bosch, S. Lazar, Ultramicroscopy, 160 (2016), 265-280, [10.1016/j.ultramic.2015.10.011](https://doi.org/10.1016/j.ultramic.2015.10.011)



### 4.3 Fast Fourier transforms
#### FFT:

Perform FFT on the current image and display in a separate window. If the image is non square, it is first padded to square with 0, from which the FFT is computed.

#### Windowed FFT:

Apply a Hann window before computing the FFT to remove the edge effect.

#### Live FFT:

Compute FFT from a selected square box on the image. The box ROI can be dragged and resized and the FFT will update automatically. The ROI is limited to square shape.

#### Mask and iFFT (only available on FFT):

Apply one or a few pairs of circular masks on the FFT spots and compute inverse FFT. More masks can be added with the "Add" button. As the masks are dragged and/or resized, the iFFT image will be calculated on-the-fly. The edge of the masks (3/10 of the mask diameter) is smoothed by a cosine function to remove the edge effect.

### 4.4 Filter

The HRTEM filters are based on the concept that the noise and crystalline signals in an high-resolution TEM image are usually distinguishable in the frequency domain. The Wiener filter has been demonstrated by Marks [[1]](#filter-ref-1) and Kilaas [[2]](#filter-ref-2), given as:

$$
\Theta_{WF}(\vb*{k})\approx\frac{\abs{F(\vb*{k})}^2-\abs{F_a(\vb*{k})}^2}{\abs{F(\vb*{k})}^2}
$$

where $F(\vb*{k})$ and $F_a(\vb*{k})$ are the Fourier transforms of raw image intensity and noise, respectively; $\vb*{k}$ denotes the reciprocal vector. $\abs{F_a(\vb*{k})}$ can be approximated by radially integrating the Fourier transform of the raw image $F(\vb*{k})$, extracting the background of the radially integrated spectrum, and inversely unpacked back to a 2D image [[3]](#filter-ref-3).

An average background subtraction (ABS) filter was derived from the Wiener filter, yielding a slightly stronger filtering effect in the intermediate regime:

$$
\Theta_{ABSF}(\vb*{k}) = \Theta_{WF}(\vb*{k})\cdot\frac{\abs{F(\vb*{k})}}{\abs{F(\vb*{k})}+\abs{F_a(\vb*{k})}}=
\frac{\abs{F(\vb*{k})}-\abs{F_a(\vb*{k})}}{\abs{F(\vb*{k})}}
$$

The non-linear filter was developed by Du [[4]](#filter-ref-4), combining the Wiener filter with a Gaussian low-pass filter. The non-linear filter is defined as:

$$
\Theta_{nl}(\vb*{k}) = \prod\limits_{i=1}^{N}[\Theta_{lp,i}(\vb*{k}) + \Theta_{WF,i}(\vb*{k}) - \Theta_{lp,i}(\vb*{k})\cdot\Theta_{WF,i}(\vb*{k})]
$$

where $\Theta_{lp}(\vb*{k})$ is the low-pass fillter at iteration $i$, and $N$ is the number of iterations.


These filters are implemented in TemCompanion, based on [hrtem_filter](https://github.com/matao1984/hrtem_filter). Users can apply these filters on images with parameters configured in the "Filter settings" dialog. Parameters are summarized below:

_Delta_ for WF, ABSF, and NL: A threshold used to extract the average background from the FFT of input images. When the difference between the previous iteration and the current background is smaller than delta% the iteration will stop. A bigger delta would preserve more FFT spots and hence more crystalline information, but consumes more time. Default is 10%.

_Bw order_: When a Butterworth lowpass filter is used standalone or in combination of these filters to remove the high frequency noise, the order controls how steep the cutoff happens. Higher order gives steeper cutoff. Default is 0.3.

_Cutoff_: A fraction in Fourier space where the low-pass filter starts to taper.

_NL Cycles_: Defines how many cycles of Wiener + Gaussian low-pass filtering are performed in the Non-Linear filter. Default is 10.

_High pass Gaussian cutoff_: A fraction in Fourier space where the cutoff of high-pass filter begins. Set to 0 for no high-pass filtering. Default is 0.

_Low pass Gaussian cutoff_: A fraction in Fourier space where the low-pass filter starts to taper. Similar to the Butterworth filter. Set to 1 for no low-pass filtering.

__Note__: When both the _High pass Gaussian cutoff_ and _Low pass Gaussian cutoff_ are specified for a valid number between 0-1, a band-pass filter is performed.


<a id="filter-ref-1"></a>[1] LD Marks, Ultramicroscopy, 62 (1996), 43. [10.1016/0304-3991(95)00085-2](https://doi.org/10.1016/0304-3991(95)00085-2)

<a id="filter-ref-2"></a>[2] R Kilaas, J. Microscopy, 190 (1998), 45. [10.1046/j.1365-2818.1998.3070861.x](https://doi.org/10.1046/j.1365-2818.1998.3070861.x)

<a id="filter-ref-3"></a>[3] T. Ma, Microsc. Microanal. 30 (2024) ozae044.213. [10.1093/mam/ozae044.213](https://doi.org/10.1093/mam/ozae044.213)

<a id="filter-ref-4"></a>[4] H Du, Ultramicroscopy, 151 (2015), 62. [10.1016/j.ultramic.2014.11.012](https://doi.org/10.1016/j.ultramic.2014.11.012)


### 4.5 Stack Operations

When an image stack is open, all frames are loaded and the first frame is displayed with a slider for frame navigation. Press ``Space`` to start/stop playback (default frame time: 100 ms, 10 Hz). The `,` and `.` keys move one frame backward/forward. Additional stack-specific operations are available in the "Stack" menu.

#### Crop stack:

Crop the entire stack from a rectangle ROI. Manual input is also allowed.

#### Rotate stack:

Rotate the entire stack counterclockwise by a given angle.

#### Flip stack:

Flip the entire stack horizontally or vertically.

#### Resampling stack:

Resample every frame of the entire stack by a given factor. e.g., A factor of 2 will upsample a 1024x1024 image to 2048x2048; and a factor of 0.5 will downsample it to 512x512.

#### Reslice stack:

Extract a slice in the way that the x is along the line ROI that can be dragged and resized, and the y is along the stack direction.

#### Sort stack:

Reorder the frames of the image stack by dragging the frames in a separate dialog. The frames can also be deleted from the context menu from a mouse right click.

#### Align stack with cross-correlation:

A reliable stack alignment method using the phase cross-correlation algorithm with sub-pixel precision. This is commonly adopted for aligning (S)TEM images. For periodic images, e.g., HR(S)TEM images with lattice, a Hann window should be applied to the images prior to compute the phase cross-correlation to suppress the periodic features. Users can also decide whether to crop the aligned frames to the common area with an option of cropping them to the biggest square.

The images can be normalized before running the alignment. This can be set by checking the "Normalize intensities before alignment" option.

The "Use phase correlation" option determines the normalization factor for the correlation calculation. If enabled, the correlation will be normalized by the magnitude of $FFT(ref) {\cdot}FFT(moving)^*$. Otherwise, no normalization is performed. Using phase correlation can help to reduce the impact of non-uniform contrast changes.

#### Align stack with optical flow iLK

Optical flow with an iterative Lucas-Kanade (iLK) solver is a commonly used non-rigid registration algorithm. TemCompanion uses [``skimage.registration.optical_flow_ilk``](https://scikit-image.org/docs/0.23.x/api/skimage.registration.html#skimage.registration.optical_flow_ilk). For best results, pre-align the stack with rigid registration first.

Available parameters:

_Window size_: Radius of the window considered around each pixel. Large window captures big shifts, but may lose small details; small window on big shifts, on the other hand, leads to unrealistic displacement fields.

_Prefilter before alignment_: Whether to prefilter the estimated optical flow before each image warp. When True, a median filter with window size 3 along each axis is applied. This helps to remove potential outliers.

_Integrate with Gaussian kernel_: If checked, a Gaussian kernel is used for the local integration. Otherwise, a uniform kernel is used. This helps to smooth the displacement field.

#### Integrate stack:

Average through all the frames along the stack direction.

#### Export as tiff stack:

Export the current image stack as a one-file tiff stack. This file can be imported into various image processing software like ImageJ, Gatan DigitalMicrograph, etc. The pixel calibration is embedded in the tiff and can usually be read by the image processing software.

#### Export as GIF animation:

Export the current image stack as gif animation. The duration of each frame can be set in the dialog. An optional label can be added to the animation, either static or dynamic with a pythonic expression with `{fn}` that denotes the frame number (starting from 1). For example, if this is a thickness stack and the thickness of each frame is 2 nm, `z = {fn*2} nm` out puts a label of "z = x nm" on each frame where x = frame number x 2. This is a good way to show the stack as movies in e.g. PowerPoint slides.

#### Save as series:

Save every frame of the entire stack into a folder. The supported image formats are described in 3.2.

### 4.6 Supported 4D-STEM functions
Due to the large size of 4D-STEM datasets, TemCompanion uses lazy loading by default. Processing functions are also implemented lazily to avoid excess RAM consumption. These operations are usually smooth on modern SSD-based systems, but may feel laggy on slower HDD-based systems. If your RAM is sufficient for in-memory processing, lazy behavior can be disabled in ``default_config.json``:
```
"4dstem_lazy": false,
```
See [Section 6](#6-default-settings) for how to change default settings.

The 4D-STEM data is displayed in two linked preview windows: a virtual image window and a diffraction window. The functions implemented are slightly different.


#### 4.6.1 Virtual image window
##### File:

This menu contains "Save as", "Copy Image to Clipboard", "New Image from Display", "Image Settings", "Close", and "Close All", which work the same way as in standard image windows. "New Image from Display" creates a copy of the current image and opens it as an image signal with full image-processing/analysis functions.

##### Process:

  - Crop: Crop data in real space (scan positions) using a rectangular ROI. Manual input is also supported.
  - Flip Horizontal/Vertical: Flip the real-space (scan positions) accordingly.

##### Analysis:

This menu contains "Set Scale", "Measure", "Measure Angle", and "Line Profile" for the current virtual image. "Set Scale" updates real-space pixel calibration (scan size) for the dataset.

##### Detector:

  - Point: A draggable point ROI on the virtual image that specifies which scan position the diffraction window displays.
  - Rectangle: A draggable and resizable rectangle that averages diffraction patterns in the selection and displays the averaged pattern in the diffraction window.

  Note that detector ROI positions can also be adjusted with arrow keys. Detector ROIs can be deleted by selecting "Delete ROI" from the right-click context menu.

##### FFT:

This menu contains "FFT", "Windowed FFT", and "Live FFT" that calculate the Fourier transforms from the current virtual image.

##### Info:

This menu displays the image information as well as the metadata.

#### 4.6.2 Diffraction window

Most functions are the same as those in the virtual image window, except for the "Detector" menu:

- Point: A draggable point ROI on the diffraction pattern from which the virtual image is calculated. As the point detector is dragged, the virtual image updates live.
- Circle: A draggable, resizable circular detector on the diffraction pattern from which a virtual bright/dark-field image is calculated. Because this can be computationally heavy, the virtual image is updated when the "Apply" button on the toolbar is clicked, or when ``ENTER`` is pressed. Additional circle detectors can be added from the right-click context menu.
- Annular: A draggable, resizable annular detector on the diffraction pattern from which an annular image (for example ADF) is calculated. As above, updates are applied when "Apply" is clicked or ``ENTER`` is pressed.
- CoM: A draggable, resizable circular detector on the diffraction pattern for center-of-mass calculations. If CoM is selected, a complex image formed by $CoM_x + iCoM_y$ is displayed in the virtual image window in phase-magnitude mode: hue indicates CoM angle, and brightness indicates CoM magnitude. For iCoM or dCoM, integrated or differentiated CoM images are calculated. Due to computational cost, results are updated when "Apply" is clicked or ``ENTER`` is pressed.
- DPC: Same as CoM, except the calculation uses an annular detector.

#### 4.6.3 Calibrate center

The center of the diffraction patterns can be calibrated if the center spots are visible, e.g., no beam stop was used in the acquisition. Calibration finds the center (x, y) of the direct beam disk in every
diffraction pattern. The result is stored as an offset from the pixel
``(width // 2, height // 2)``. The **Test** button runs only the rough CoM
detection on the current pattern and marks its center with a crosshair. It does
not perform template matching or plane fitting. The display is centered using
integer-pixel shifts, while subpixel offsets are retained for spot finding and
strain mapping.

Center calibration always uses a two-stage workflow:

1. **Rough centers.** A thresholded center of mass (CoM) is calculated in the
   selected subregion for each pattern. The **Threshold** and optional Gaussian
   filter control this initial detection.
2. **Averaged probe.** All original, unfiltered patterns are aligned by
   shifting each rough center to the pixel center using integer pixel shifts,
   then averaged. Gaussian filtering, when enabled, is used to find the rough
   centers but is not applied to the patterns before averaging.
3. **Probe template.** A square region centered on the middle pixel of
   the averaged pattern is examined. The calibration selection is square; its
   side length caps the probe crop. The region is smoothed with
   a Gaussian of sigma 0.7 pixel. Its 10th percentile is used as a background
   estimate, and the threshold is halfway between that value and the maximum.
   The pixels strictly above the threshold that are connected to the maximum
   (including diagonal connections) define the disk region. The unweighted
   center of those pixels gives the template center. If the region contains
   $N$ pixels, its equivalent-circle radius is $r = \sqrt{N/\pi}$ pixels.
   This is a threshold-based estimate, not necessarily the physical disk edge.
   The 10th percentile is a heuristic and can be affected by the background and
   selection size.
   The raw probe is a square crop of the averaged pattern centered on the
   estimated disk center using subpixel interpolation. Its half-width is
   $\max(3, \lceil 3r \rceil + 1)$ pixels, reduced as needed so the probe is no
   larger than the selected square. This raw probe and its estimated
   radius are saved with the calibration for later sigmoid spot finding.

   Optionally, select **Use synthetic probe** to replace the measured probe
   with a circular logistic disk. Set **Radius** to **Auto** to use the
   threshold-based estimate above, or enter a positive radius in diffraction
   pixels. The selected square must be large enough for that radius. The
   synthetic intensity at distance $d$ from the probe center is
   $1/(1+\exp(4(d-r)/w))$, where the fixed edge width is $w=1$ pixel.
   The synthetic probe and its chosen radius are saved instead of the measured
   probe and reused for sigmoid spot finding. Ordinary intensity and edge spot
   finding continue to use their existing measured templates.

   **Use Sigmoid
   kernel** modifies the probe by subtracting a normalized cosine-squared radial
   profile. Its inner radius is $1.2r$ and its outer radius is $\min(3r, h)$,
   where $h$ is the probe's half-width. If $h \leq 1.2r$, enlarge the center
   calibration selection and calibrate again before using the sigmoid kernel.
   **Match edge images**
   instead uses the Gaussian gradient magnitude of the selected intensity
   template, including the synthetic probe when selected.
   These options are mutually exclusive. With neither selected, the template
   uses intensity matching. **Apply Gaussian filter** smooths the search
   patterns but does not smooth the sigmoid-modified template.
4. **Refined centers.** The selected template is moved over each pattern in the
   subregion centered on that pattern's rough CoM, within one disk radius (at
   least 4 pixels). The highest local zero-mean normalized cross-correlation is
   refined by cubic-spline interpolation to 0.01-pixel steps. This step size is
   not the accuracy, which depends on noise and disk shape.
5. **Stored offsets and display.** The refined centers are stored as
   subpixel-precision offsets and used for spot finding and strain mapping. The
   displayed diffraction pattern is centered using an integer-pixel shift.

If template matching finds no clear correlation peak for a pattern, the center of
mass result from the rough alignment is used for that pattern, and the status bar
reports how many patterns did so. If the initial CoM detects no center (no pixel
above the threshold), calibration stops with an error and no offsets are applied.
Adjust the selection box or threshold and try again.

With **Apply Gaussian filter before center detection** (checked by default), the
data is smoothed with sigma 1 pixel for both rough CoM detection and matching.
The sigma 0.7 smoothing used to estimate the radius is applied independently of
this option. **Use Sigmoid kernel** and **Match edge images** are unchecked by
default. Edge matching uses Gaussian gradient magnitudes (sigma 1 pixel) of the
template and each pattern. If Gaussian filtering is enabled, it is applied
before the gradient filter. Edge matching and the Sigmoid kernel are mutually
exclusive; selecting either clears the other.

**Plane fitting**

If plane fitting is enabled (default), a plane is fitted by least squares to the x centers
over the scan coordinates, and another to the y centers, and every center is
replaced by the value of the plane. This suppresses pixel-to-pixel noise, but is
only suitable when the true center drifts linearly across the scan. This is usually the case for the real world 4D-STEM datasets. The fitted plane is used as the real centers for each diffraction pattern.


**Effect of center calibration**

After calibration, the virtual image and any displayed rectangular diffraction
average are recalculated using the new offsets.
Detector shifts are rounded to the nearest pixel;
pixels outside the recorded diffraction pattern contribute zero and do not
wrap around. CoM/DPC calculations use coordinates relative to the shifted
detector. Rectangular scan selections display the average of the aligned
diffraction patterns, with missing edge pixels contributing zero to the average.
These calculations do not modify the underlying 4D data. Cropping, flipping,
or correcting bad pixels clears the calibration.

#### Strain mapping

The crystal strain can be calculated by measuring the diffraction spots and comparing with a known reference. Let $\vb*{g}_i$ be the position of spot $i$ in the
reference pattern and $\vb*{g}'_i$ its position at one scan position. The two are related by
a $2 \times 2$ matrix $M$ (Affine transformation matrix):

$$\vb*{g}'_i = M \vb*{g}_i$$

where

$$
M = \mqty(a_{11} & a_{12} \\ a_{21} & a_{22})
$$

The diagonal terms $a_{11}$ and $a_{22}$ control scaling, while the off-diagonal terms $a_{12}$ and $a_{21}$ control rotation and shear.

To solve $M$, we need at least two **non-colinear** vectors $\vb*{g}_0 (x_0, y_0)$, $\vb*{g}_1 (x_1, y_1)$, and their positions in the scan position $\vb*{g}'_0 (x'_0, y'_0)$, $\vb*{g}'_1 (x'_1, y'_1)$. The exact solution is:

$$M = G' G^T \left( G G^T \right)^{-1}, \qquad
G = \mqty(x_0 & x_1 \\ y_0 & y_1), \qquad G' = \mqty(x'_0 & x'_1 \\ y'_0 & y'_1)$$

When multiple diffraction spots are found, $M$ is fitted by least squares:

$$M = \arg\min_{M} \sum_i \left\| \vb*{g}'_i - M \vb*{g}_i \right\|^2$$


Diffraction spots are reciprocal vectors, so the real-space deformation gradient $F$ is:

$$F = \left( M^{-1} \right)^T$$

To extract the scaling and rotation terms from the deformation gradient $F$, **polar decomposition** is used:

$$F = R U, \qquad
R = \mqty(\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta), \qquad
\theta = \operatorname{atan2}\left( F_{21} - F_{12},\; F_{11} + F_{22} \right)$$

$$U = R^T F$$

Then the **Strain tensor** is calculated as:

$$
E = \mqty(\varepsilon_{11} & \varepsilon_{12} \\ \varepsilon_{21} & \varepsilon_{22}) = U - I
$$

$$\varepsilon_{xx} = \varepsilon_{11}, \qquad
\varepsilon_{yy} = \varepsilon_{22}, \qquad
\varepsilon_{xy} = \varepsilon_{12} = \varepsilon_{21}$$

The rotation term can be extracted from $R$:

$$\omega = \atan2(\frac{r_{21}}{r_{11}})$$

If there is an angle offset between the diffraction patterns and the scan direction, $E$ must be rotated back to the scan coordinates:

$$\mqty(\varepsilon_{11} & \varepsilon_{12} \\ \varepsilon_{21} & \varepsilon_{22})
= C^T \left( U - I \right) C, \qquad
C = \mqty(\cos\phi & -\sin\phi \\ \sin\phi & \cos\phi)$$

$\phi$ is defined as a counter-clockwise rotation from the scan coordinates to diffraction coordinates.

The strain analysis should follow this workflow:

1. **Calibrate center.** Without center calibration, the pattern center (Qx//2, Qy//2) is used for spot finding and strain calculation.

2. **Find spots.** Define two basis vectors by dragging the red circle (1, 0) and the green circle (0, 1) over. The outlined circles show the predicted fitting regions for the diffraction spots. Set the index extent in the dialog to include more fitting regions. Set the minimum correlation to reject really weak spots so the peak searching remains high confidence level.
Click **Test current pattern** to preview detected spots as yellow dots without
changing saved results. Click **Find all** to analyze every scan position in the background. Yellow dots then show detected spots for the selected scan position; the overlay is hidden for a rectangular
scan selection. Use **Analyze → Clear Diffraction Spots** to remove the results.

Spot positions are refined by template matching. If center calibration saved a probe,
the template is cut from that probe. Otherwise, it is cut from the center disk of the
pattern averaged over all scan positions (aligned first if the center is calibrated).
For intensity and edge matching, the square is about 1.4 times the disk radius,
limited by the circle radius and the available probe size. The same template is used
for all spots and scan positions, so
the circles should be large enough to cover a disk, but not so large to exclude neighboring spots.
The selected template is matched within each fitting circle using normalized
cross-correlation, and the peak is located to a fraction of a pixel. A spot is
reported as undetected if the correlation is below **Minimum correlation**
(default 0.50; 1 is a perfect match).

The optional **Apply Gaussian filter** (sigma 1 pixel) smooths the matching
images. **Use Sigmoid kernel**, unchecked by default for spot finding, modifies
the spatial template before using the same local matching process:

1. Use the raw probe and radius saved during center calibration. The probe is
   bounded by the square calibration selection. Without a saved calibration
   probe, estimate the center-disk radius $R$ using the threshold-based area
   method described under **Calibrate center** and crop a square with half-width
   $\max(3, \lceil 3R \rceil + 1)$ pixels. The Gaussian option does not smooth
   this crop when constructing the kernel.
2. Normalize the probe crop $P$ so that its pixels sum to one. No background
   level is subtracted from the probe; the 10th percentile mentioned in the
   radius-estimation method is used only to identify the disk for estimating
   $R$.
3. Generate a radial profile centered on the crop. Let $H$ be its half-width,
   $R_{\mathrm{in}} = 1.2R$ and $R_{\mathrm{out}} = \min(3R, H)$. The probe
   must be large enough that $R_{\mathrm{out}} > R_{\mathrm{in}}$; otherwise,
   enlarge the center calibration selection and calibrate again. At distance
   $r$ from its center, the profile is

   $$
   S(r) = \begin{cases}
   1 & r \leq R_{\mathrm{in}}, \\
   \cos^2\left(\frac{\pi}{2}\frac{r-R_{\mathrm{in}}}
   {R_{\mathrm{out}}-R_{\mathrm{in}}}\right)
     & R_{\mathrm{in}} < r < R_{\mathrm{out}}, \\
   0 & r \geq R_{\mathrm{out}}.
   \end{cases}
   $$

4. Normalize $S$ so its pixels also sum to one, then subtract it from $P$.
   The resulting template sums to zero and typically has a negative region
   around the disk.

This modified template is matched within each fitting circle using the same
local zero-mean normalized cross-correlation, subpixel peak refinement, and
**Minimum correlation** cutoff as the ordinary intensity template. The cutoff
uses the sigmoid-modified template itself, not a separate intensity template.
This is an independent implementation inspired by py4DSTEM, not a call to the
py4DSTEM library. Gaussian filtering smooths the diffraction pattern being
searched, but not the sigmoid-modified template. Adjust the minimum correlation
and vector radius for
the data, and inspect the results. The strain reference uses the same spot settings.
Alternatively, **Match edge images**, unchecked by default, matches the Gaussian
gradient magnitudes of the center-disk template and each pattern. It cannot be
combined with **Use Sigmoid kernel**; selecting either clears the other. The
minimum correlation applies to the selected edge images.

3. **Get Strain Map.** Drag or resize the rectangle on the virtual image to choose an unstrained
reference region. The diffraction panel shows the average pattern of that
region with the same fitting circles and detection settings as spot finding.
For the reference, each pattern in the region is shifted by its exact subpixel
center offset (linear interpolation) before averaging, so all centers coincide
at (Qx//2, Qy//2). Press **Proceed** to locate the reference spots and calculate the strain maps.

Set **Diffraction pattern rotation** to the angle, in degrees, from the scan
coordinates to the diffraction pattern coordinates. With y pointing down, a positive angle is counterclockwise. The **display limit** fields set the symmetric color limits (default
±0.1 for strains and ±2° for rotation); they can also be changed in each map's
image settings.

## 5. Batch Convert

The Batch Convert module can be used to convert multiple images into "tiff + png", "tiff", "png", and "jpg" formats. The tiff format contains 16-bit signed integers with the pixel calibration embedded, and can be imported into other image processing software like ImageJ and Gatan DigitalMicrograph, which can read the pixel calibration. This is the most convenient way to convert emd files into GMS I have found so far.

All other formats are lossy conversion, which convert the original data into unsigned 8-bit int. These formats are good for direct use, but not ideal for image analysis as some data are lost in the conversion. Also, the pixel size information is not kept in these formats. A scale bar can be added if the "Scale bar" option is checked.

Image metadata can also be exported with conversion if "Export metadata" is checked. Metadata is saved in JSON format, which is human-readable and can be opened by most text editors.

Optionally, one or multiple filters can be applied to the converted images. This can be configured by clicking the "Also apply filters" button.

The Batch Convert is programmed to employ multiple threads of the CPU that can significantly speed up the conversion. By default the number of threads is set to 8 or the maximum number of the available CPU threads, whichever is smaller. While more threads give faster conversion, it is advised to preserve at least 1-2 threads to handle the normal tasks of your computer.

## 6. Default settings

Some default settings for TemCompanion are saved in the default_config.json file. If installed through pip, this file should be under the src/TemCompanion folder. For Windows bundles, it should be under ./_internal/TemCompanion folder. For the one app MacOS bundle, right click on the TemCompanion.app and select "Show package contents", then navigate to Contents/Resources/TemCompanion. The available default settings are as follows:

  "cmap": "gray", -> Default colormap for images;

  "fft_cmap": "inferno", -> Default colormap for FFTs;

  "vmin": null, -> No effect;

  "vmax": null, -> No effect;

  "pvmin": 0.1, -> Default percentile to calculate the vmin for images;

  "pvmax": 99.9, -> Default percentile to calculate the vmax for images;

  "fft_pvmin": 30, -> Default percentile to calculate the vmin for FFTs;

  "fft_pvmax": 99.9, -> Default percentile to calculate the vmax for FFTs;

  "4dstem_pvmin": 0.1, -> Default lower percentile for 4D-STEM diffraction image contrast;

  "4dstem_pvmax": 99, -> Default upper percentile for 4D-STEM diffraction image contrast;

  "4dstem_lazy": true, -> Load 4D-STEM data lazily by default when supported by the selected reader;

  "gamma": 1.0, -> Default gamma correction;

  "scalebar": true, -> Whether to display a scalebar;

  "color": "yellow", -> Default color of the scalebar;

  "location": "lower left", -> Default position for the scalebar;

  "scale_size": 20, -> Default font size of the scalebar text;

  "dimension": "si-length", -> No effect;

  "colorbar": false, -> Whether to add a colorbar to images;

  "colorwheel": true, -> Default state of the "Show color wheel" setting for complex images;

  "edgesmooth": 0.3, -> Default edge smooth factor for iFFT from masks;

  "playback_speed": 100, -> Default playback speed in ms for stack images;

  "alignment_precision": 0.01, -> Subpixel precision for stack alignment with cross-correlation

  "filter_parameters": -> Default filter parameters;

  "Apply WF": false, -> Whether to apply WF for batch conversion

  "WF Delta": "10",

  "WF Bw-order": "4",

  "WF Bw-cutoff": "0.3",

  "Apply ABSF": false, -> Whether to apply ABSF for batch conversion

  "ABSF Delta": "10",

  "ABSF Bw-order": "4",

  "ABSF Bw-cutoff": "0.3",

  "Apply NL": false, -> Whether to apply NL for batch conversion

  "NL Cycles": "10",

  "NL Delta": "10",

  "NL Bw-order": "4",

  "NL Bw-cutoff": "0.3",

  "Apply Bw": false, -> Whether to apply Bw for batch conversion

  "Bw-order": "4",

  "Bw-cutoff": "0.3",

  "Apply GS": false, -> Whether to apply Gaussian for batch conversion

  "GS-hp-cutoff": "0",

  "GS-cutoff": "0.3"

  "default_open": "Velox emd Files (*.emd)", -> Default file type for "Open Images";

  "default_open_4dstem": "EMPAD Files (*.xml)", -> Default file type for "Open 4D-STEM";

  "default_batch_open": "Velox emd Files (*.emd)", -> Default file type for the Batch Convert;

  "default_save": "16-bit TIFF Files (*.tiff)" -> Default file type for save images.

  "gpa": -> Default settings for GPA

  "mask_r": 20, -> Default mask radius for standard GPA

  "edgesmooth": 0.3, -> Default edge smooth factor for standard GPA

  "algorithm": "standard", -> Default algorithm

  "window_size": 20, -> Window size for WFR phase retrieval for adaptive GPA

  "step_size": 4, -> Step size for WFR phase retrieval for adaptive GPA

  "sigma": 10, -> Default sigma for the Gaussian window function for adaptive GPA

  "vmin": -0.1, -> Default display lower limit for strain maps

  "vmax": 0.1 -> Default display upper limit for strain maps


## 7. Citation

If TemCompanion helped your TEM image analysis in a publication, please cite:

Tao Ma, TemCompanion: An open-source multi-platform GUI program for TEM image processing and analysis, _SoftwareX_, __2025__, 31, 102212. [doi:10.1016/j.softx.2025.102212](https://doi.org/10.1016/j.softx.2025.102212).

bibtex:
```
@article{MA2025102212,
title = {TemCompanion: An open-source multi-platform GUI program for TEM image processing and analysis},
journal = {SoftwareX},
volume = {31},
pages = {102212},
year = {2025},
doi = {10.1016/j.softx.2025.102212},
author = {Tao Ma}
}
```

## 8. Change history

See [CHANGELOG.md](https://github.com/matao1984/temcompanion/blob/main/CHANGELOG.md) for the full history.

<!-- CHANGELOG_SNIPPET_START -->

### 2.0.0b1
- Added calibrate center for 4D-STEM data
- Suuport strain mapping from 4D-STEM data by quantifying spot positions

### 1.4.2
- Fixed a bug in loading stack images with 3d arrays caused by the construction of color wheel.
- Fixed incorrect positions for stack reslicing.
- For image stacks, determine the contrast limits based on the entire stack data.
- Fixed auto range adds 1 blank pixel on the image.
- Added HDF5Loader dialog to explore and open any dataset saved in hdf5 format.
- Drag-and-drop behavior has been changed: images and 4D datasets can be dropped onto the Open Image/4D-STEM buttons.

### 1.4.1
- All 4D-STEM processing was changed to lazy operations with Dask arrays by default.
- Added support for NanoMegas ASTAR block files (*.blo)
  - The centering and distortion calibration information in the file header is saved in the metadata, but not applied.
  - The diffraction calibration is in cm/pixel. To get the correct scale in 1/nm, use scale = R / (Lλ) where:
    - R is the original calibration in cm/pixel;
    - L is the calibrated camera length in cm;
    - λ is the electron wave length in nm.
- Fixed reading DigitalMicrograph files saved in GMS 3.6.2.
- Added indicators on image when measuring peaks from line profile.
- Save numpy files with metadata saved in json.

### 1.4.0
- Added support for 4D-STEM data.
- Supported formats:
  - EMPAD (*.xml + *.raw)
  - USID (*.hdf5)
  - Gatan DigitalMicrograph (*.dm3, *.dm4) (Experimental)
  - py4DSTEM (*.h5, *.hdf5) (Experimental)
  - Numpy Array Files (*.npy)
- Available functions for 4D-STEM data include:
  - View and navigate the 4D data in both real space and reciprocal space
  - Crop and flip data in both spaces
  - Calibrate both real space and reciprocal space
  - Generate virtual image from point, circle, or annular detectors with interactive and resizable ROIs
  - Average diffraction patterns from selected regions in real space
  - CoM, iCoM, dCoM, DPC, iDPC, and dDPC reconstruction from 4D-STEM data

### 1.3.4
- Added support for complex images (e.g., DPC or CoM) with options for phase (default), magnitude, real, and imaginary.
- Added dialog for exporting gif animation with customizable frame time and label.
- Minor bug fixes.

### 1.3.3
- Fixed a bug in live FFT handling unit conversion.
- Fixed set scale dialog not showing the correct units.
- Changed handle colors for line ROIs to indicate the start (yellow) and end points (blue).
- Added scale size option in the scalebar settings.

### 1.3.2
- Updated `filters.gaussian_lowpass` function to take a `hp_cutoff_ratio` so it can work as low-pass, high-pass, or band-pass.
- Modified DPC reconstruction functions to use this filter for high pass. The original `gaussian_high_pass` has been dropped.
- Updated DPC reconstruction to support non-square images.
- Added a `default_config.json` file for default parameters.
- Added multiprocess support in batch conversion to speed up conversion.
- Added value validation for most input parameters to prevent crashes.
- Added angle measurement tool.
- Simplified radial integration operations.
- Added User Guide manual and linked it to the main UI.
- UI remembers the last file type for open and save dialogs.
- Fixed error in `rgb2gray` function.
- Fixed CoM encountering all-zero window in some cases.
- Improved alignment algorithms.
- Fixed incorrect FFT measurement in live FFT mode.
- Updated pyqtgraph 0.14 handling for reciprocal space unit power.
- Added reorder dialog for importing image series with custom order and deletion.
- Added rotate image and stack by aligning a line ROI to horizontal.

### 1.3.1
- Reorganized the project structure.
- Redesigned the main UI with pyqtgraph to improve rendering performance.
- Optimized operation workflow with pyqtgraph functions.
- Modified filters to support non-square images.
- Live iFFT also supports non-square images.

### 1.3.0dev
- Restructured code with DPC, GPA and filter modules separated.
- Used a separate thread for time-consuming tasks while keeping the GUI responsive.
- Added progress bar for long-running tasks.
- Fixed close event handling to delete all child widgets.
- Set output to float32 for stack alignment.
- Added save stack as gif animation.
- Added reslice stack from a line.
- Added live FFT on stacks.
- Added filters for entire image stack.
- Redesigned the slider for image stack navigation.
- Added keyboard shortcuts for stack playback (`Space`, `,`, `.`).
- Added gamma correction for image adjustment.
- Rewrote some filter functions.
- Added radial integration from a selected center.
- Added arrow-key movement for crop region, live FFT region, and FFT masks.
- iFFT filtered image now auto-updates if a mask is present.

### 1.2.6
- Fixed app crash when measuring on live FFT.
- Fixed windowed FFT not working on non-calibrated images.
- Added automatic window positioning with functions.
- Added selecting reference area for GPA.
- Added adaptive GPA with WFR algorithm.
- Improved memory consumption.

### 1.2.5
- Improved rendering speed for interactive measuring and line profile using blitting.

### 1.2.4
- Fixed incorrect data type handling in stack operations that caused app crash.
- Added save metadata option for batch conversion.

### 1.2.3
- Fixed an incorrect definition of high-pass filter in DPC reconstruction that caused UI crashes on non-square images.
- Fixed dDPC output type from `int16` to `float32`.
- Added support for *.mrc files (image stack only), including metadata txt file when present.
- Added import image series of the same type in one folder.
- Added "Sort stack" function to reorder and delete frames in a stack.
- Changed copy image shortcut to `Ctrl+Alt+C` / `Cmd+Option+C` and released `Ctrl+C` / `Cmd+C` back to system copy.

### 1.2.2
- Added right-click menu.
- Added save as 8-bit TIFF and color TIFF.
- Stack can now be exported as 8-bit/color TIFF, PNG, and JPG.
- Added image size checks before computing DPC to prevent crashes.
- Fixed the micrometer symbol display in scalebar.

### 1.2.1
- Added drag-and-drop file support in main UI and batch converter.
- Figure now tries to keep aspect ratio upon resizing in most cases.
- Added mini colorbar option at top-right corner.
- Minor bug fixes.

### 1.2
- Added diffraction pattern measurement.
- Added simple math (add, subtract, multiply, divide, inverse) on two images or stacks.
- Added iDPC and dDPC calculation from 4 or 2 images/stacks with angle input and auto-guess by minimum curl or maximum contrast.
- Fixed unit parsing for values with extra spaces (e.g., `1 / nm`).
- Added save type: 32-bit float TIFF.

### 1.1
- Added geometric phase analysis.
- Added resampling (up and down).
- Improved mode switching between measure, line profile, etc.
- Added manual vmin/vmax input with slider.
- Fixed import issues for some TIFF images with missing modules.

### 1.0
- Significant update with redesigned UI, separated from old EMD-converter.
- Batch converter function calls old EMD-converter for batch conversion.
- Added flip image and stack.
- Added custom colormap transitioning from black at zero intensity.
- Released standalone bundles for Windows x64 and macOS ARM.

### 0.6
- Fixed crop and crop stack having the same effect in stack images.
- Improved speed for interactive measurement and line profile.
- Improved measurement result display.
- Improved unit conversion between image and FFT.
- Added shortcuts for most functions.
- Added FFT mask and iFFT filtering.
- Improved image settings dialog.

### 0.5
- Made line ROIs in measurement and line-profile modes draggable and resizable.
- Added scalebar customization (on/off, color, location, etc.).
- Added copy image directly to clipboard for pasting into PowerPoint and similar apps.

### 0.4
- New feature: Live FFT with resizable window
- Added axes viewer to view image size, scale, etc.
- Hold shift key to crop a square
- Import image formats like tif, png, jpg, etc, both rgb and grayscale

### 0.3
- New feature: "Stack" menu for image stacks
  - Crop stack
  - Rotate stack
  - Export stack or series
  - Align stack with phase cross-coreelation (rigid) or optical flow iLK (non-rigid)
  - Integrate stack
  - Improved font and color for the frame slider for image stacks
- Fixed filter parameters cannot be set
- Added two low-pass filters: Butterworth and Gaussian
- Remove filter menu on FFT images

### 0.2
- New feature: Extract line profile from an image.
  - The line width can be defined.
  - Customize the plot apperance, e.g., color, xlim, ylim.
  - Measure the line profile both horizontally and vertically with mouse drag
- Added status bar at the bottom of the figure window with prompt
- Improved FFT measurement to be more robust and accurate
- Move FFT measurement function to FFT image only
- Added "Cancel" button to the crop function
- Added export metadata to json and pkl
- Added angle measurement for distance measurement

### 0.1
- First version!

<!-- CHANGELOG_SNIPPET_END -->
