notes:

To establish whether to do least squares, ridge, or LASSO:
- least squares is good for fit that data as closely as possible
- ridge if most coefficients should make a difference, and there are a lot of them
- LASSO if you predict only some coefficients should matter, so the rest can go to 0

i predict that more coefficients should have an effect because all coefficients, such as
interconnect sizes and device size will have a big difference in analog

SPICE netlist for the device values
GDS for the geometry of the entire layout
PEX scores, what we want to predict in the future

total 14870 for miller
training 70% = 10,409
validation 15% = 2230
test 15% = 2231

in the dataset, it's not perfectly split to these rows, so i moved the row by around 10 rows
to use circuits that have different device parameters

difference between pex 1, 2, and 3 is they are at different frequencies?

mae is the linear version of mse
- mse squares, so outlier error is amplified
- mae assumes outliers don't dominate the score
rmse just puts the mse (which squared the original) back into original units
- a large difference between mae and mse/rmse means outliers make a large impact

the .logspace going from (-3, 3) to (-6, 6) only changes the best_mse in ridge.py, it doesn't change the other numbers
- therefore, the regularization has small effect, we are very close to least squares.
- we should look at nonlinear as a result of this
    also look at nonlinear because analog circuits have nonlinear factors

I want to try rbf kernel to test if nonlinearity will make changes
- naturally though, the neural network may provide the best results

apparently a two-layer neural network works well as a baseline for tabular data
- but im thinking we might as well just do a CNN since we have the template for it, and it can preserve the spatial weights

overall, in every model adding the geometry features actually makes the error larger
- device only is a good prediction

we used manual math instead of pytorch for the neural network in the end because we had already done so for hw4
- the CNN we built for hw4 using pytorch was meant for an image, not our tabular data

selection.py was added for the purpose of not just predicting the pex score, but also
seeing if the best actual layout was chosen, using selection regret as a statistical measure
to do so. This makes it possible that a model gave terrible predictions, but chose great layouts

OTA LPF only has 6 unique device configs, generalization is probs not high for that family

trying more circuit types and families, as well as different data splits (like 50/25/25) are potential areas of improvement

because the different splits see a lot of variation, cross-validation would be another area of improvement. right now though, selection bias would be introduced if we re-deal the split based on the results(?)

it seems that pex3 is always the score that is improved the most throughout different models and ways that i try to improve the performance
- higher frequency is affected by small-signal more, which are parasitic caps and layout-dependent (impedance = 1/jC) source: https://thalia-da.com/why-high-frequency-design-makes-analog-ic-migration-so-challenging/