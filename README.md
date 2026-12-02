# Heartbreak Detector

A model that only learned healthy hearts, and got surprised by sick ones.

Group C, 1MD049 Contemporary Methods, Task 2: JEPA and World Models.
Chidinma Deborah Ezeoke, Dan Zhang and Diyanshu Kundu.

## Overview

We asked whether a JEPA video model can detect heart disease without ever seeing a sick heart. A frozen pretrained encoder turns each cardiac MRI clip into features. A predictor, trained on healthy hearts only, fills in hidden parts of the heartbeat. How wrong its guess is (the "surprise") becomes one anomaly score per patient, and we measure how well that score separates sick from healthy patients with AUROC.

The project is split into three questions, each owned by one group member.

## Who did what

| Part | Question | Owner | Folder |
|---|---|---|---|
| Q1 | When in the heartbeat does sickness show? | Chidinma Deborah Ezeoke | |
| Q2 | Does motion matter? Video model vs image model | Dan Zhang | [q2/](q2/) |
| Q3 | Which diseases does it catch, and why? | Diyanshu Kundu | |
