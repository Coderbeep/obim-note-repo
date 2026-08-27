- [ ] Changing title of the note should not be blueish color. It should be standard reddish color. Title acceptation should focus on the editor (even when empty editor).
- [ ] Gitlab issue integration.

dsasdasd
# Things to verify
- [x] Check newly downloaded ERA5 from ARCO:
    - [x] contains: `6m_accumulated_precipitation`
    - [x] contains: `1m_accumulated_precipitation
    - [x] uses proper latitude/longitude conventions
- [x] Check if all HRRR monthly packets downloaded properly.
- [x] Inspect HRRR NaN values for the missing timestamps. Check if the lack of precpitation is always connects with the lack of that specific timestamp overall.
- [x] Adjust regridding for the DANRA (not all variables have been included in the configuration) check this


Aurora applies transformations to:
- snow depth
- total precipitation
- snowfall