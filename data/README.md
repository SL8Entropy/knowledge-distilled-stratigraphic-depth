# Data

The model trains on the 773 labelled wells of the ROGII Wellbore Geology Prediction
competition on Kaggle. The data is not redistributed here; download it from the
competition page (after accepting its rules) and place the files as:

    data/train/<well_id>__horizontal_well.csv   # MD, X, Y, Z, GR, TVT_input, TVT
    data/train/<well_id>__typewell.csv          # TVT, GR

`TVT_input` is the known part of the path (missing after the anchor); `TVT` is the label.
The split is fixed: the first 618 sorted well ids train, the remaining 155 validate.
