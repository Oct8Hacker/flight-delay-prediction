# Flight delay prediction — data and exploratory analysis

## Data sources

The flight dataset comes from 18 monthly archives of the U.S. Bureau of Transportation Statistics Reporting Carrier On-Time Performance table, covering January 2023 through June 2024. The project downloaded the original archives on November 27, 2026 UTC and recorded the SHA-256 digest of each downloaded archive. The manifest records the source URLs, sizes and row counts. Original UTC timestamps marked `file_mtime` come from the recorded file modification times. [BTS table documentation](https://www.transtats.bts.gov/TableInfo.asp?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ) · [Project data manifest](https://github.com/Oct8Hacker/flight-delay-prediction/blob/main/data/MANIFEST.md)

OurAirports provides airport coordinates and identifiers. The project pins the source CSV to a repository commit and uses the coordinates to resolve IANA time zones. Historical surface weather comes from the Iowa Environmental Mesonet ASOS archive. The project selected 30 airports by departure count in the development period and collected 462,183 weather observations from the configured January 2023 to June 2024 window. [Pinned OurAirports CSV](https://raw.githubusercontent.com/davidmegginson/ourairports-data/a9426f7711df70678dfb745ceaa3d8891bf98328/airports.csv) · [Iowa Environmental Mesonet ASOS archive](https://mesonet.agron.iastate.edu/request/download.phtml)

### Data access and attribution

BTS makes the monthly flight archives publicly available through TranStats. The BTS table documentation and archive listing give access to the data without stating a dataset-specific license. [BTS table documentation](https://www.transtats.bts.gov/TableInfo.asp?QO_fu146_anzr=b0-gvzr&gnoyr_VQ=FGJ) · [TranStats archive listing](https://transtats.bts.gov/PREZIP/)

OurAirports releases its data into the public domain. The Iowa Environmental Mesonet places the materials it publishes in the public domain and requests attribution to the Iowa Environmental Mesonet of Iowa State University. [OurAirports terms of use](https://ourairports.com/data/) · [IEM usage policy](https://mesonet.agron.iastate.edu/disclaimer.php)

## Cleaning and target definition

The raw data contain 10,309,218 scheduled flight records. The cleaned table contains 10,172,609 records after removing 136,609 cancellations. It retains diverted flights and leaves their actual arrival times missing. A flight is labeled late when its actual gate departure is at least 15 minutes after its scheduled gate departure. Scheduled local times are converted to UTC using the airport time zone, with `2400` interpreted as midnight on the following day. Actual UTC times are derived from scheduled UTC times and the recorded signed delays where available. Tail normalization restores the missing `N` prefix in numeric Allegiant registrations such as `323NV`. [Cleaning report](https://github.com/Oct8Hacker/flight-delay-prediction/blob/main/reports/tables/cleaning_report.csv) · [Cleaning implementation](https://github.com/Oct8Hacker/flight-delay-prediction/pull/3)

The pipeline also writes a schedule table containing the full schedule, including cancellations and diversions. Both tables share a stable source-row flight identifier. Features that reconstruct what was known at a checkpoint use the schedule table because cancellation status may only become known later. The full schedule also preserves the identity of an aircraft’s immediately preceding scheduled leg when that leg was cancelled. [Raw schedule implementation](https://github.com/Oct8Hacker/flight-delay-prediction/pull/12)

## Exploratory data analysis

The EDA used 8,964,862 flights scheduled through April 30, 2024 UTC, of which 20.3% were late. The project reserved May 1 as a gap and started the held-out period on May 2. The previous-leg analysis linked 8,569,917 target flights to an eligible immediately preceding scheduled flight for the same aircraft. It required the previous departure to be recorded by the target’s scheduled departure and applied an 18-hour limit on the scheduled turnaround. [EDA notebook](https://github.com/Oct8Hacker/flight-delay-prediction/blob/main/notebooks/01_eda.ipynb)

Among eligible links, 10.8% of target flights departed late when the preceding flight departed early. The rate was 61.2% when the preceding departure was 60 to 119 minutes late. These descriptive rates measure the association within the eligible development records. [Previous-leg delay figure](https://github.com/Oct8Hacker/flight-delay-prediction/blob/main/reports/figures/eda_previous_leg_delay.png)

## Checkpoint weather features

For each flight and checkpoint, the G4 feature builder uses the origin airport’s latest observation timestamped at or before the checkpoint, within a three-hour lookback. For equal timestamps, it prefers the report with the most populated weather fields and uses source order to resolve any remaining tie. If an eligible observation is unavailable, the weather measurements and observation age are missing and a flag records the gap. At six and one hour before scheduled departure, 5,849,465 and 5,849,470 of the 5,849,747 development flights at the selected airports had eligible observations, respectively. These counts measure feature coverage. [G4 implementation and audit](https://github.com/Oct8Hacker/flight-delay-prediction/pull/18)
