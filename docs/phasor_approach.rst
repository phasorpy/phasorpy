Phasor approach
===============

"The phasor approach to fluorescence lifetime imaging, and more recently
hyperspectral fluorescence imaging, has increased the use of these
techniques, and improved the ease and intuitiveness of the data analysis.
The fit-free nature of the phasor plots increases the speed of the analysis
and reduces the dimensionality, optimization of data handling and storage.
The reciprocity principle between the real and imaginary space--where the
phasor and the pixel that the phasor originated from are linked and can be
converted from one another--has helped the expansion of this method.
The phasor coordinates calculated from a pixel, where multiple fluorescent
species are present, depends on the phasor positions of those components.
The relative positions are governed by the linear combination properties of
the phasor space. According to this principle, the phasor position of a
pixel with multiple components lies inside the polygon whose vertices are
occupied by the phasor positions of these individual components and the
distance between the image phasor to any of the vertices is inversely
proportional to the fractional intensity contribution of that component to
the total fluorescence from that image pixel.
The higher the fractional intensity contribution of a vertex, the closer is
the resultant phasor. The linear additivity in the phasor space can be
exploited to obtain the fractional intensity contribution from multiple
species and quantify their contribution."
(quoted from :ref:`Malacrida et al., 2021 <malacrida-2021>`)

The following resources provide an overview of the history, theory,
applications, and implementations of the phasor approach:

Wiki
----

- `Phasor approach to fluorescence lifetime and spectral imaging
  <https://en.wikipedia.org/wiki/Phasor_approach_to_fluorescence_lifetime_and_spectral_imaging>`__.
  *Wikipedia* (2025)

Talks
-----

- Enrico Gratton.
  `The phasor approach to FLIM and FRET
  <https://www.lfd.uci.edu/workshop/2021/>`__.
  *15th LFD Workshop* (2021)

- Leonel Malacrida.
  `Spectral phasors
  <https://www.lfd.uci.edu/workshop/2021/>`__.
  *15th LFD Workshop* (2021)

- Alexander Vallmitjana Lees.
  `Clustering and unmixing in the phasor space
  <https://www.lfd.uci.edu/workshop/2021/>`__.
  *15th LFD Workshop* (2021)

- David Jameson.
  `Introduction to phasors <https://www.lfd.uci.edu/workshop/2019/>`__.
  *14th LFD Workshop* (2019)

- David Jameson.
  `A brief history of phasors <https://www.lfd.uci.edu/colloquium/>`__.
  *LFD Colloquium* (2020)

Articles
--------

-
  .. _vallmitjana-2022:

  Vallmitjana A, Lepanto P, Irigoin F, Malacrida L.
  `Phasor-based multi-harmonic unmixing for in-vivo hyperspectral imaging
  <https://doi.org/10.1088/2050-6120/ac9ae9>`__.
  *Methods Appl Fluoresc*. 11(1): 014001 (2022)

-
  .. _torrado-2022:

  Torrado B, Malacrida L, Ranjit S.
  `Linear combination properties of the phasor space in fluorescence imaging
  <https://doi.org/10.3390/s22030999>`__.
  *Sensors*. 22(3): 999 (2022)

-
  .. _malacrida-2021:

  Malacrida L, Ranjit S, Jameson DM, Gratton E.
  `The phasor plot: a universal circle to advance fluorescence lifetime
  analysis and interpretation
  <https://doi.org/10.1146/annurev-biophys-062920-063631>`__.
  *Annu Rev Biophys*. 50:575-593 (2021)

-
  .. _ranjit-2018:

  Ranjit S, Malacrida L, Jameson DM, Gratton E.
  `Fit-free analysis of fluorescence lifetime imaging data using the phasor
  approach <https://doi.org/10.1038/s41596-018-0026-5>`__.
  *Nat Protoc*. 13(9): 1979-2004 (2018)

-
  .. _malacrida-2017:

  Malacrida L, Jameson DM, Gratton E.
  `A multidimensional phasor approach reveals LAURDAN photophysics in NIH-3T3
  cell membranes <https://doi.org/10.1038/s41598-017-08564-z>`__.
  *Sci Rep*. 7(1): 9215 (2017)

-
  .. _fereidouni-2012:

  Fereidouni F, Bader AN, Gerritsen HC.
  `Spectral phasor analysis allows rapid and reliable unmixing of fluorescence
  microscopy spectral images <https://doi.org/10.1364/OE.20.012729>`__.
  *Opt Express*. 20(12): 12729-41 (2012)

-
  .. _digman-2008:

  Digman MA, Caiolfa VR, Zamai M, Gratton E.
  `The phasor approach to fluorescence lifetime imaging analysis
  <https://doi.org/10.1529/biophysj.107.120154>`__.
  *Biophys J*. 94(2): L14-16 (2008)

-
  .. _redford-clegg-2005:

  Redford GI, Clegg RM.
  `Polar plot representation for frequency-domain analysis of fluorescence
  lifetimes <https://doi.org/10.1007/s10895-005-2990-8>`__.
  *J Fluoresc*. 15(5): 805-15 (2005)

-
  .. _clayton-2004:

  Clayton AHA, Hanley QS, Verveer PJ.
  `Graphical representation and multicomponent analysis of single-frequency
  fluorescence lifetime imaging microscopy data
  <https://doi.org/10.1111/j.1365-2818.2004.01265.x>`__.
  *J Microscopy*. 213(1): 1-5 (2004)

Software
--------

Several software packages implement the phasor approach for analyzing
luminescence time-resolved or spectral images:

.. list-table::
   :header-rows: 0

   * - **Library**
     - :ref:`PhasorPy <phasorpy>`,
       :ref:`tttrlib <tttrlib>`,
       :ref:`FLIMLib <flimlib>`:sup:`2`,
       :ref:`PyFLI <pyfli>`:sup:`2`,
       :ref:`BrightEyes <brighteyes>`:sup:`2`,
       :ref:`FLIM_tools <flim_tools>`:sup:`2,4`,
       :ref:`Cell-analysis-tools <cell_analysis_tools>`:sup:`2,4`
   * - **Desktop**
     - :ref:`SimFCS <simfcs>`:sup:`3,4`,
       :ref:`FLIM Playground <flim_playground>`:sup:`1`,
       :ref:`FLIMKit <flimkit>`:sup:`1`,
       :ref:`FLUTE <flute>`,
       :ref:`FLIMPA <flimpa>`,
       :ref:`GSLab <gslab>`,
       :ref:`AlliGator <alligator>`,
       :ref:`Spectral Phasors Analysis <spectral_phasors_analysis>`:sup:`2`,
       :ref:`HySP <hysp>`:sup:`3,4`,
       :ref:`FlimFast <flimfast>`:sup:`3,4`
   * - **Napari**
     - :ref:`Napari-phasors <napari_phasors>`:sup:`1`,
       :ref:`FLIMari <flimari>`:sup:`1`,
       :ref:`Napari-flim-phasor-plotter <napari_flim_phasor_plotter>`,
       :ref:`FLOPA <flopa>`:sup:`2`,
       :ref:`Napari-live-flim <napari_live_flim>`:sup:`2,4`
   * - **ImageJ**
     - :ref:`Spectral/Time Gated Phasor PlugIns <phasor_plugins>`:sup:`4`
   * - **Notebook**
     - :ref:`PhasorAnalysis <phasor_analysis>`,
       :ref:`PhasorIdentifier <phasor_identifier>`:sup:`4`,
       :ref:`PhasorPlots for dummies <phasorplots_for_dummies>`:sup:`2,4`
   * - **Matlab**
     - :ref:`FLIMfit <flimfit>`:sup:`2`,
       :ref:`PAM <pam>`:sup:`2`,
       :ref:`Instant-FLIM-Analysis <instant_flim_analysis>`:sup:`4`
   * - **Commercial**:sup:`3`
     - :ref:`FLIM Studio <flim_studio>`,
       :ref:`VistaVision <vistavision>`,
       :ref:`SPCImage <spcimage>`,
       :ref:`LAS X <lasx>`,
       :ref:`Luminosa <luminosa>`,
       :ref:`EzTime <eztime>`,
       :ref:`LIFA <lifa>`,
       :ref:`Photonscore.One <photonscore_one>`,

| :sup:`1` Uses PhasorPy internally.
| :sup:`2` GPL-licensed.
| :sup:`3` Proprietary or closed-source.
| :sup:`4` Legacy: no known maintenance activity for at least 2 years.

Details:

-
  .. _phasorpy:

  `PhasorPy <https://github.com/phasorpy/phasorpy/>`__
  is an open-source Python library for the analysis of luminescence lifetime
  and hyperspectral images using the phasor approach.
  The library enables reproducible phasor-based FLIM and HSI workflows.
  It provides tools to read microscopy data in many file formats and to
  calculate, calibrate, filter, visualize, and interconvert phasor coordinates,
  lifetimes, and signals. Phasor coordinates can be exported to standard
  formats and analyzed through region-of-interest selection in phasor space,
  cluster detection, multi-component unmixing, FRET efficiency and
  concentration estimation.
  It is distributed under the permissive MIT license.

-
  .. _simfcs:

  `Globals for Images - SimFCS <https://www.lfd.uci.edu/globals/>`__
  is a free, closed-source, Windows desktop application for fluorescence image
  analysis, visualization, simulation, and acquisition.
  The software was developed by Enrico Gratton during 1998-2022 at the
  Laboratory for Fluorescence Dynamics. It provides a broad set of features
  for phasor analysis of fluorescence lifetime and hyperspectral images.
  Many `tutorials <https://www.lfd.uci.edu/globals/tutorials/>`__ are
  available.

-
  .. _napari_phasors:

  `Napari-phasors <https://github.com/napari-phasors/napari-phasors>`__
  is a napari plugin for phasor analysis based on PhasorPy.
  The plugin is distributed under the BSD-3-Clause license.

-
  .. _napari_flim_phasor_plotter:

  `Napari-flim-phasor-plotter <https://github.com/zoccoler/napari-flim-phasor-plotter>`__
  is a napari plugin to interactively load and show raw FLIM single images
  and series and generate phasor plots.
  The plugin is distributed under the BSD-3-Clause license.

-
  .. _napari_live_flim:

  `Napari-live-flim <https://github.com/uw-loci/napari-live-flim>`__
  is a napari plugin for real-time TCSPC-FLIM analysis based on FLIMLib.
  The plugin is distributed under the GPLv3 license.

-
  .. _flopa:

  `FLOPA <https://github.com/IMCF-Biocev/FLOPA>`__
  is a napari plugin for FLIM data opening, processing, and analysis.
  The plugin is distributed under the GPLv3 license.

-

  .. _flimari:

  `FLIMari <https://github.com/GuangchenW/FLIMari>`__
  is a napari plugin for FLIM analysis. It provides an interactive,
  phasor-based lifetime visualization and analysis pipeline.
  The plugin is distributed under the MIT license.
-
  .. _hysp:

  `HySP <https://bioimage.usc.edu/software.html#HySP>`__
  is a free, closed-source, multiplatform desktop application developed by
  Francesco Cutrale for the analysis of multidimensional, hyper- and
  multi-spectral data using the phasor approach.

-
  .. _flute:

  `FLUTE <https://github.com/LaboratoryOpticsBiosciences/FLUTE>`__,
  the Fluorescence Lifetime Ultimate Explorer, is an open-source Python GUI
  for interactive phasor analysis of FLIM data developed by Chiara Stringari
  and others. The software is distributed under the BSD-3-Clause license.

-
  .. _flimpa:

  `FLIMPA <https://github.com/SofiaKapsiani/FLIMPA>`__
  is an open-source GUI application designed for phasor-plot analysis of
  raw TCSPC-FLIM data. The software is written in Python and distributed
  under the BSD-3-Clause license.

-
  .. _gslab:

  `GSLab <https://github.com/AlexVallmitjana/GSLab>`__
  is an open-source platform for advanced phasor analysis in fluorescence
  microscopy written in MATLAB by Alexander Vallmitjana, released under
  the CC BY 4.0 license.

-
  .. _alligator:

  `AlliGator <https://github.com/smXplorer/AlliGator>`__
  is an open-source software for fluorescence lifetime image data
  analysis using the phasor approach and standard nonlinear fitting.
  The software is written in LabVIEW for Windows by Xavier Michalet.

-
  .. _brighteyes:

  `BrightEyes <https://github.com/VicidominiLab>`__
  is a collection of open-source software for the acquisition, analysis,
  and simulation of image-scanning microscopy data, including FLIM-phasor
  analysis of time-resolved images. The software is written in Python/VHDL
  by the lab of Giuseppe Vicidomini and distributed under the GPL v3 license.

-
  .. _flim_playground:

  `FLIM Playground <https://github.com/skalalab/flim_playground>`__
  is an open-source software to extract single-cell features from FLIM
  raw data and analyze extracted features using visual-analytic modules.
  The software is written in Python, is web deployable, and is distributed
  under the MIT license.

-
  .. _flimkit:

  `FLIMKit <https://github.com/alex1075/FLIMKit>`__
  is an open-source Python toolkit focused on PTU-based FLIM data. It includes
  a phasor analysis workflow and is distributed under the MIT license.

-
  .. _pyfli:

  `PyFLI <https://github.com/vkp217/pyfli-pkg>`__
  is an open-source Python platform for Fluorescence Lifetime Imaging
  (FLI) data simulation, processing and visualization, including phasor
  analysis.
  The library is distributed under the AGPL-3.0 license.

-
  .. _flim_tools:

  `FLIM_tools <https://github.com/jayunruh/FLIM_tools>`__
  is an open-source Python library for linear unmixing and phasor tools for
  FLIM analysis developed by Jay Unruh. The library is distributed under
  the GPL v2 license.

-
  .. _tttrlib:

  `tttrlib <https://github.com/Fluorescence-Tools/tttrlib>`__
  is an open-source C++ and Python library to read, write, and process
  time-tagged time-resolved (TTTR) data. It includes functions for computing
  and correcting phasor coordinates. The library is distributed under the
  BSD license.

-
  .. _spectral_phasors_analysis:

  `Spectral Phasors Analysis <https://github.com/DBP008/spectral-phasors-analysis>`__
  is a Python application to explore spectral phasors through simulations and
  analyze experimental data. The software is distributed under the AGPL-3.0
  license.

-
  .. _phasor_analysis:

  `PhasorAnalysis <https://zenodo.org/records/15616954>`__
  is a Jupyter notebook for the PhasorScope project, an open, integrated
  platform for multiplexed bioluminescence microscopy. The notebook is
  designed to run on Google Colab and is distributed under the MIT license.

-
  .. _phasor_identifier:

  `PhasorIdentifier <https://github.com/Mariochem92/PhasorIdentifier>`__
  is a Jupyter notebook to analyze FLIM files, including masking, cell
  segmentation, pH correlation, nanoscale effects, and precise quantification.
  The notebook is distributed under CC BY-NC 4.0.

-
  .. _phasor_plugins:

  `Spectral Phasor PlugIn <https://web.archive.org/web/20250621131318/http://spechron.com/Spectral%20Phasor-Introduction.aspx>`__
  and
  `Time Gated Phasor PlugIn <https://web.archive.org/web/20240910041344/http://spechron.com/Time%20gated%20Phasor%20Introduction.aspx>`__
  are open-source ImageJ plugins by Farzad Fereidouni, which provide
  visualization, segmentation, and unmixing of time-resolved and spectral
  images using the phasor approach. The software is distributed under an
  unknown license and was last updated in 2013.

-
  .. _phasorplots_for_dummies:

  `PhasorPlots for dummies <https://github.com/Jalink-lab/phasor-plots>`__
  is a Jupyter notebook to teach the analysis of FLIM/FRET by phasor plots.
  The notebook is implemented in R and licensed under the GPL v3.

-
  .. _flimlib:

  `FLIMLib <https://flimlib.github.io>`__ is an exponential curve fitting
  library used for Fluorescent Lifetime Imaging (FLIM). It includes a function
  to calculate phasor coordinates from time-resolved signals.
  FLIMLib is licensed under the GPL v3.

-
  .. _flimfit:

  `FLIMfit <https://github.com/flimfit/FLIMfit>`__ is an open-source,
  MATLAB-based tool to analyze and visualize time-resolved data from FLIM
  measurements including TCSPC and wide-field time-gated imaging.
  It includes a segmentation tool based on the phasor approach.
  The affiliated `FlimReader <https://github.com/flimfit/FlimReader>`__
  library provides file readers for FLIM data including TTTR.
  FLIMfit is licensed under the GPL v2.

-
  .. _pam:

  `PAM <https://pam.readthedocs.io/en/latest/phasor.html>`__
  is an open-source GUI-based MATLAB package for the analysis of fluorescence
  experiments. The phasor analysis includes regions of interest, fractions,
  triangular mixtures, and FRET estimation. PAM is licensed under the GPL v3.

-
  .. _instant_flim_analysis:

  `Instant-FLIM-Analysis <https://github.com/yzhang34/Instant-FLIM-Analysis>`__
  is an open-source MATLAB-based program that analyzes data acquired with an
  "instant FLIM" system. It supports image segmentation based on phasor plot
  regions of interest and K-means clustering.

-
  .. _cell_analysis_tools:

  `Cell-analysis-tools <https://github.com/skalalab/cell-analysis-tools>`__
  is an open-source Python library for the analysis of single cell imaging
  data, including phasor analysis of FLIM data.
  The library is distributed under the GPL v3.

-
  .. _flim_studio:

  `FLIM Studio <https://www.flimlabs.com/software/>`__
  is commercial software by FLIM LABS, a vendor of portable devices for
  fluorescence lifetime imaging and spectroscopy. The software provides
  real-time FLIM phasor-plot analysis, AI-driven phasor-plot analysis
  techniques, and an application programming interface. Python modules
  by FLIM LABS are available on `GitHub <https://github.com/FLIMLABS>`__.

-
  .. _vistavision:

  `VistaVision <https://iss.com/software/vistavision>`__
  is a commercial Windows desktop application by ISS, Inc., for confocal
  microscopy applications, including instrument control, data acquisition,
  and data processing. It performs image segmentation of FLIM images via
  the phasor plot.

-
  .. _spcimage:

  `SPCImage <https://www.becker-hickl.com/literature/documents/flim/spcimage-ng/>`__
  is a commercial Windows desktop application by Becker & Hickl (tm) for
  TCSPC-FLIM data analysis. It performs image segmentation of time-resolved
  data via the phasor plot.

-
  .. _lasx:

  `LAS X <https://www.leica-microsystems.com/science-lab/phasor-analysis-for-flim-fluorescence-lifetime-imaging-microscopy/>`__
  is a commercial Windows desktop application by Leica Microsystems.
  The software uses phasors to track microenvironmental changes,
  select components for signal multiplexing, and determine FRET efficiency.

-
  .. _luminosa:

  `Luminosa <https://www.picoquant.com/products/category/fluorescence-microscopes/luminosa-single-photon-counting-confocal-microscope#documents>`__
  is a commercial Windows desktop application by PicoQuant GmbH, which includes
  single molecule detection, FCS, and time-resolved imaging methods.
  The InstaFLIM module supports simultaneous TCSPC and phasor analysis
  for ROI determination.

-
  .. _eztime:

  `EzTime <https://www.horiba.com/int/scientific/products/detail/action/show/Product/eztime-software-6283/>`__
  is commercial software by HORIBA Scientific. It allows real-time TCSPC
  image analysis and visualization, including phasor plots, in conjunction
  with the FLIMera wide-field camera.

-
  .. _lifa:

  `LIFA <https://lambertinstruments.com/lifa-software>`__
  is commercial software by Lambert Instruments to record and analyze
  fluorescence lifetime images, integrating all Lambert hardware.

-
  .. _photonscore_one:

  `Photonscore.One <https://www.photonscore.de/one/>`__
  is commercial software for fluorescence lifetime imaging. It provides
  lifetime fitting, time-series analysis, and phasor plots. The software can
  be controlled through Python calls and AI agents.

-
  .. _flimfast:

  `FlimFast <https://www.cgohlke.com/flimfast/>`__
  was a research-grade Windows desktop application for frequency-domain,
  full-field, fluorescence lifetime imaging at video rate, developed by
  Christoph Gohlke during 2000-2002 at UIUC. It enabled phasor vs intensity
  plots of FLIM images during real-time acquisition.

The following software packages are related to FLIM analysis but are primarily
fitting-based and therefore not included in the phasor-focused list above:

-
  .. _flimj:

  `FLIMJ <https://flimj.github.io/>`__
  is an open-source ImageJ toolkit for fluorescence lifetime image data
  analysis based on FLIMLib, licensed under the GPL v3.

-
  .. _flimx:

  `FLIMX <https://github.com/M-Klemm/FLIMX/>`__
  is an open-source MATLAB package to determine and analyze the fluorescence
  lifetime in time-resolved fluorescence data.

-
  .. _flimview:

  `FLIMVIEW <https://github.com/mgckind/flimview>`__ is an open-source,
  lightweight Python package for FLIM image processing.
