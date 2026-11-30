# Proposed video script (about 4 minutes; rehearse and time)

Use 5–6 slides: question, data/splits, models, results, sensitivity, conclusion. All three authors speak. The assignments below are suggested speaker roles, not claims about who did each experiment.

## Kate — question, data, and predictors (~1:20)
Our question is whether recent team performance improves game-level Major League Baseball attendance prediction beyond team identity, schedule, and historical attendance. This is a predictive question, not a claim that winning causes fans to attend. Attendance forecasts can help teams plan staffing and ballpark operations.

We used Retrosheet regular-season data. There are 36,270 games from 2008 through 2024 after excluding pandemic seasons and games without positive attendance. We reserved 2025 as the final test set. Our original contextual inputs are the home team, visiting team, month, and weekday. We added the home team's mean attendance from the previous eligible season. That historical mean is also our benchmark.

To test the added value of performance, we constructed four features for each team: season-to-date winning fraction, last-ten-game winning fraction, average runs scored, and average runs allowed over the last ten games. Every contributing result is from a strictly earlier date. We exclude suspended games from performance histories and use previous-season information for early-season predictions.

## Irenka — methods and validation (~1:15)
We compared ridge regression and a random forest, each with and without the performance features. Ridge is the course baseline, and the forest lets us test whether more flexible relationships are useful. The reduced and augmented models use the same games, so our comparison isolates the predictive value of adding the feature set.

We tuned model settings using six expanding-window folds, with each validation season occurring after its training data. We then evaluated on 2024 for development. The original contextual ridge had an MAE of 5,894, compared with 5,308 for the historical benchmark. Adding historical attendance reduced ridge MAE to 4,423. Including performance reduced it further to 4,199. We froze our modeling choices, refit through 2024, and evaluated 2025 once.

Our primary metric is mean absolute error in attendees. We compare paired absolute errors for each game, and calculate 95 percent bootstrap intervals by resampling whole dates and, separately, whole home teams. This accounts for different sources of dependence.

## Rachel — final results and limitations (~1:30)
Our final test contains 2,423 games. Ridge with historical attendance has an MAE of 5,398; adding performance lowers it to 5,096. That's a reduction of 302 attendees per game, or 5.6 percent. Both paired bootstrap intervals are positive: 232 to 363 when resampling dates, and 174 to 431 when resampling teams.

The random forest also benefits from performance features, with MAE falling from 5,387 to 4,918. Although it has the lowest observed MAE, we cannot confidently say it outperforms the performance ridge because the team-level interval for that comparison includes zero.

We also decided in advance to report results excluding Athletics and Rays home games because those teams played in temporary ballparks. The performance gain remains positive for both models under both resampling schemes. So the result is not driven solely by the temporary stadiums.

Our conclusion is that recent performance provides additional out-of-time predictive information for both fitted model families. However, the models omit factors like ticket prices, promotions, and stadium capacity, and the intervals do not jointly capture all sources of dependence. We also have only one final test season. This is evidence of predictive value, not a causal claim about winning.

End on the central confidence-interval figure and display the paper/repository link.
