# V01 (2025/7-2025/8)
- Offline code only on UB CCR
- `DD_chem` (directional derivative with linearly fitted topo and chem corrections) pre-saved over temporal intervals, including 180-day (pretraining frames) and 14- to 42-day (training frames) intervals each with phase shifts
- Train/val sets split over temporal intervals, so the train/val sets are not independent
- Frames cropped at fixed positions and sampled randomly sampled at epoch-dependent fractions
- Only area-source U-Net with FiLM temporal modulation
- Instrument kernel learned per-pixel. The lack of smoothness leads to overfitting to the noise
- Show early growing season corn NOx signal
- Wrapped up as the poster in TEMPO meeting in August 2025

# V02 (2025/9-2026/2)
- GitHub:`IDS/landtype_nn.py`
- TEMPO is explored by adding diurnal sine/cosine
- Point source MLP added with time and lat/lon as inputs. No sensible results
- Instrument kernel updated as super Gaussian
- Laplacian smoothness loss, negativity loss, variance loss, FFT loss, and correlation loss explored using val loss and inference results
- Negative emissions and correlation between sources
- Wrapped up as proposal to NSF CAIG in February 2026

# V03 (2026/2-2026/4)
- GitHub:`{CAREER/nnfitting.py;drivers/train_chemfit.py}`
- Modernize config
- Steer away from emission fitting; focus on fitting chem (and topo) terms from the `DD` (directional derivative) on low-emission mask, assuming negligible emission
- Each sample's loss normalized by estimated error from xy/rs realizations
- Train/val sets split by dates instead of aggregated temporal intervals, so train/val are independent
- Overwhelming tendency to overfit. Joint tuning of image-wise smoothness and batch-wise smoothness consistency needed to decrease the val loss
- Wrapped up as seminar talk at Harvard on April 10, 2026

# V04 (2026/4-2026/10)
- GitHub:`{IDS/nnfitting.py;drivers/train_cefit.py}`
- Chem fit and emission fit combined directly using `DD` as the fitting target
- Randomization of cropping starting points, enabling fully coverage of the cropped frames and spatial smoothness
- U-Net output channels forced positive, so the chem term fills negative `DD` and area emissions fill the positive `DD`. Negative and correlated area emissions fixed
- Point MLP rewritten using only time as input. Systematic comparison with CEMS
- Push from 3-monthly (91-day) to monthly (28- and 35-day) temporal intervals for frame aggregation
- Wrapped up as manuscript submitted to JGR-MLC in October 2026

# V05 (2026/11-present)
- GitHub:`IDS/v05/*.py`
- Data handling rewritten. Train/val split only on dates, independent of data. Use the stream concept to dynamically load daily frames, accumulate on the corresponding temporally aggregated frames, and offload the daily frames when done. Overcoming the memory bottleneck and agnostic to instrument/product
- Super Gaussian kernel accounts for lon stretch at different lat. Multiple kernel learned for different instruments
- Local hour added consistently to handle LEO/GEO the same way
- Temporal encoders added to handle seasonal/diurnal/long-term variability separately and consistently for area and point sources
- Beyond S5PNO2. Tested on TEMPO NO2 and IASI/CrIS NH3
- Frame-wide diagnostics (e.g., R2) added in inference
- Current results in AGU 2026 presentations

# Tests of interest in v05
- Joint domains. Midwest + northeast/south/west, each domain as a separate stream saved separately or cropped from a master CONUS frame
- Inter-product bias learned from overlapping observations (e.g., TROPOMI vs. TEMPO 13 local hour). As a scaling of the kernel?
- Expanding the number of area sources. Where is the limit? Is there an optimal granularity from current ~8 land types to the full 100+ types in the CDL?
- Any interests in OMI-TROPOMI-TEMPO multi-decade sequence?
- What is the limit of temporal representation? When to stop when pushing for shorter/noisier temporal frames? What are the optimal number of temporal harmonics? How can point source MLP vs. CEMS help answer these questions?
- As spatial, temporal, and sectoral coverage and complexity increase, where is the limit of the current FiLM-U-Net + MLP architecture?
- Methane. CAFO and landuse adoptable from NH3. Need good oil/gas/coal activity proxies as predictors. Other bias-related predictors (wind divergence, albedo)?

# Outlook for v06
- As v05 opens more data/domain beyond S5PNO2 in midwest, v06 advances likely in model. If there is a limit of U-Net, what is the next architecture, transformers?
- How can different spatiotemporal domains and instrument/species synergize? Is there a path to a foundation-like model that learns from `DD` everywhere all the time and from all products?
