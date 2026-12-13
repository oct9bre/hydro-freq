"""Short, plain-language explanations of Hydro-Freq concepts.

This module is deliberately pure Python: it imports nothing from NumPy, Pandas,
SciPy or Matplotlib so ``hydro-freq explain`` can answer immediately.  It is the
quick answer; ``docs/concepts.md``, ``docs/tutorial.md`` and the notebooks are the long
answer.  Each entry therefore ends with a pointer to the fuller documentation
instead of copying it.
"""

from __future__ import annotations

import difflib
import re
import textwrap
from dataclasses import dataclass

from hydro_freq.style import Style, ljust


@dataclass(frozen=True)
class Explanation:
    """One term and the text used to explain it on the command line."""

    term: str
    title: str
    one_line: str
    text: str
    aliases: tuple[str, ...] = ()
    see_also: tuple[str, ...] = ()
    related: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe representation of this entry."""
        return {
            "term": self.term,
            "title": self.title,
            "one_line": self.one_line,
            "text": self.text,
            "aliases": list(self.aliases),
            "see_also": list(self.see_also),
            "related": list(self.related),
        }


_TERMS: tuple[Explanation, ...] = (
    Explanation(
        term="ams",
        title="Annual Maximum Series",
        one_line="One largest event per year — the data Hydro-Freq expects.",
        text=(
            "An AMS is a list with one value per year: the biggest rainfall or "
            "peak flow that year.  Using only the annual maximum keeps the "
            "observations independent and makes the question simple: how big "
            "is the event we expect once every T years?\n\n"
            "Every value must be present, numeric and finite.  Hydro-Freq never "
            "silently drops a missing or invalid year; use an inclusion column "
            "if you deliberately want to exclude one."
        ),
        aliases=("annualmaximumseries", "annualmaximum", "annualmaxima", "yearlymaxima"),
        see_also=("docs/concepts.md section 2", "docs/spec.md"),
        related=("return-period", "data"),
    ),
    Explanation(
        term="return-period",
        title="Return period T",
        one_line="A '100-year' event is exceeded on average once in 100 years.",
        text=(
            "The return period T is the average waiting time between events "
            "that exceed a chosen size.  It does not mean one event exactly "
            "every 100 years — two can happen in consecutive years, and none "
            "can happen for 200 years.\n\n"
            "The matching non-exceedance probability is q = 1 - 1/T, so T = 100 "
            "means q = 0.99 and a 1% chance of exceedance in any one year.  "
            "Hydro-Freq estimates the size X_T by reading the fitted curve at "
            "that probability."
        ),
        aliases=(
            "t", "returnperiod", "returnperiods", "recurrenceinterval", "recurrence",
            "100year", "100yearflood", "100yearrainfall",
        ),
        see_also=("docs/concepts.md section 2", "docs/tutorial.md"),
        related=("q", "quantile", "cdf"),
    ),
    Explanation(
        term="q",
        title="Non-exceedance probability q",
        one_line="The chance a year's value stays below a given size.",
        text=(
            "q is the probability that the observed value is at or below some "
            "threshold.  It is the horizontal axis of a frequency plot and is "
            "the input to a quantile: x(q) = ppf(q).\n\n"
            "q is not the exceedance probability.  The two add to one: "
            "exceedance = 1 - q = 1/T for a return period T."
        ),
        aliases=("nonexceedance", "nonexceedanceprobability", "probability", "probabilityofnonexceedance"),
        see_also=("docs/concepts.md section 2", "docs/spec.md"),
        related=("return-period", "quantile", "cdf"),
    ),
    Explanation(
        term="quantile",
        title="Quantile (also called PPF)",
        one_line="The value belonging to a given probability — the design flood.",
        text=(
            "A quantile answers the inverse question to the CDF: 'which value "
            "has probability q of not being exceeded?'  In code this is the "
            "percent point function, ppf(q).\n\n"
            "For Gumbel the formula is x(q) = loc - scale * ln(-ln(q)).  "
            "Setting q = 1 - 1/T gives the T-year design value X_T.  "
            "Hydro-Freq never rounds intermediate values."
        ),
        aliases=("ppf", "designvalue", "xt", "percentpointfunction", "inverse-cdf"),
        see_also=("docs/spec.md", "docs/concepts.md section 5"),
        related=("cdf", "return-period", "gumbel"),
    ),
    Explanation(
        term="cdf",
        title="Cumulative distribution function",
        one_line="The curve giving the probability of being at or below a value.",
        text=(
            "The CDF maps a value x to the probability that a year's observation "
            "is no larger than x.  The Gumbel CDF is "
            "F(x) = exp(-exp(-(x - loc) / scale)).\n\n"
            "It is the inverse of the quantile function: cdf(ppf(q)) is "
            "approximately q.  When Hydro-Freq reports a fitted probability "
            "for an observed value, it is evaluating this curve, not counting "
            "ranks."
        ),
        aliases=("distributionfunction", "cumulativedistributionfunction", "cumulative"),
        see_also=("docs/spec.md", "docs/concepts.md section 5"),
        related=("quantile", "q", "gumbel"),
    ),
    Explanation(
        term="loc",
        title="Location parameter loc",
        one_line="Where the distribution sits on the value axis (HYFRAN calls it u).",
        text=(
            "loc shifts the whole fitted curve left or right.  A larger loc "
            "means larger floods for the same return period.\n\n"
            "HYFRAN prints this quantity as u.  Hydro-Freq uses loc and scale "
            "everywhere, including in JSON output, so there is one name for "
            "the same quantity."
        ),
        aliases=("u", "location", "locationparameter"),
        see_also=("docs/concepts.md sections 2 and 10", "README.md"),
        related=("scale", "xi", "gumbel"),
    ),
    Explanation(
        term="scale",
        title="Scale parameter scale",
        one_line="How spread out the distribution is (HYFRAN calls it alpha).",
        text=(
            "scale stretches the fitted curve.  A larger scale means a wider "
            "range of possible floods and a steeper increase with return "
            "period.  It must always be greater than zero.\n\n"
            "HYFRAN prints this quantity as alpha.  Hydro-Freq uses scale in "
            "code and reports; they are the same number."
        ),
        aliases=("alpha", "spread", "scaleparameter"),
        see_also=("docs/concepts.md sections 2 and 10", "README.md"),
        related=("loc", "xi", "gumbel"),
    ),
    Explanation(
        term="xi",
        title="GEV shape parameter xi",
        one_line="Tail heaviness: xi = 0 is Gumbel, xi > 0 gives bigger long-return floods.",
        text=(
            "xi controls the shape of the upper tail.  With xi = 0 the GEV "
            "reduces exactly to Gumbel.  A positive xi gives an unbounded, "
            "heavier tail, so 50- and 100-year estimates rise sharply; a "
            "negative xi gives a bounded upper end.\n\n"
            "Sign conventions differ between tools: SciPy's genextreme uses "
            "c = -xi, and HYFRAN prints k = -xi.  Hydro-Freq always uses xi "
            "and converts at the boundary.  The estimator is bounded to "
            "(-0.9, 2.0) for numerical stability."
        ),
        aliases=("shape", "shapeparameter", "k", "gevshape"),
        see_also=("docs/concepts.md sections 2 and 5", "README.md"),
        related=("gev", "gumbel", "mle"),
    ),
    Explanation(
        term="gumbel",
        title="Gumbel (EV1) distribution",
        one_line="A two-parameter extreme-value distribution with a light tail.",
        text=(
            "Gumbel is the simplest extreme-value family here: just loc and "
            "scale, equivalent to GEV with xi fixed at zero.  It is a common "
            "starting point for annual maxima.\n\n"
            "In Hydro-Freq the default estimator for Gumbel is MoM, not MLE.  "
            "Its MLE is available with -e mle; our solution is exact and has a "
            "slightly higher likelihood than the value printed in the HYFRAN "
            "screenshots, so do not expect identical numbers there."
        ),
        aliases=("ev1", "gumbelr", "extremevalue1"),
        see_also=("docs/cheat-sheet.md", "docs/concepts.md section 7"),
        related=("gev", "xi", "mom", "mle"),
    ),
    Explanation(
        term="gev",
        title="Generalized Extreme Value distribution",
        one_line="Gumbel plus a shape parameter xi that controls the tail.",
        text=(
            "GEV adds one parameter, xi, to loc and scale.  That extra freedom "
            "lets the data decide how heavy the upper tail is, which matters a "
            "lot for long return periods.\n\n"
            "Our GEV MLE matches the HYFRAN screenshots to the printed "
            "precision.  GEV MoM uses a different moment convention, so its "
            "numbers are not expected to match.  AIC/BIC are meaningful only "
            "for MLE fits."
        ),
        aliases=("generalizedextremevalue", "generalisedextremevalue", "gevfit"),
        see_also=("docs/cheat-sheet.md", "docs/concepts.md sections 5 and 7"),
        related=("xi", "gumbel", "mle"),
    ),
    Explanation(
        term="mom",
        title="Method of Moments (MoM)",
        one_line="Fit by matching the sample's mean and spread.",
        text=(
            "MoM chooses parameters so the distribution's mean and standard "
            "deviation match the sample.  It is fast and needs no optimiser, "
            "which is why it is the default for Gumbel here.\n\n"
            "Gumbel MoM must use the sample standard deviation with ddof=1.  "
            "MoM does not maximise likelihood, so AIC/BIC are omitted for "
            "these fits rather than reported with a misleading value."
        ),
        aliases=("methodofmoments", "moments", "methodofmomentsestimator"),
        see_also=("docs/concepts.md section 5", "docs/tutorial.md"),
        related=("mle", "pwm", "gumbel"),
    ),
    Explanation(
        term="mle",
        title="Maximum Likelihood Estimation (MLE)",
        one_line="Pick the parameters that make the observed data most likely.",
        text=(
            "MLE searches for the parameters that give the highest joint "
            "probability (likelihood) of the observed sample.  Hydro-Freq "
            "checks optimiser convergence and reports a failure instead of "
            "quietly returning a bad fit.\n\n"
            "Because it truly maximises likelihood, only MLE fits get AIC and "
            "BIC.  Comparing information criteria between MLE and MoM fits "
            "would be meaningless."
        ),
        aliases=("maximumlikelihood", "likelihood", "maximumlikelihoodestimation"),
        see_also=("docs/concepts.md section 5", "docs/spec.md"),
        related=("mom", "pwm", "aic", "bic"),
    ),
    Explanation(
        term="pwm",
        title="Probability-Weighted Moments (PWM / L-moments)",
        one_line="Fit from weighted averages of the sorted data; often steadier for skewed samples.",
        text=(
            "PWM estimators use weighted averages of the ordered observations "
            "rather than raw powers.  L-moments are the same idea expressed in "
            "a different basis.\n\n"
            "They tend to be less sensitive to a single extreme value than "
            "MoM, which makes them popular in hydrology for short, skewed "
            "records.  All eight families offer a PWM estimator with -e pwm."
        ),
        aliases=("lmoments", "lmoment", "probabilityweightedmoments", "l-moment"),
        see_also=("docs/concepts.md sections 5 and 7", "docs/tutorial.md"),
        related=("mom", "mle", "ams"),
    ),
    Explanation(
        term="bootstrap",
        title="Bootstrap simulation",
        one_line="Pretend the fitted curve is true, generate fake histories, refit, repeat.",
        text=(
            "A bootstrap generates many fake annual-maximum series of the same "
            "length by sampling from the fitted distribution.  Each one is "
            "refitted with the same estimator, producing a cloud of possible "
            "answers.\n\n"
            "That cloud gives both uncertainty intervals and calibrated "
            "goodness-of-fit p-values.  Every run uses an explicit replicate "
            "count (-n) and seed (-s), so results are reproducible."
        ),
        aliases=("resampling", "simulation", "refits"),
        see_also=("docs/concepts.md sections 5 and 6", "docs/testing.md"),
        related=("p-value", "intervals", "seed"),
    ),
    Explanation(
        term="p-value",
        title="p-value (goodness of fit)",
        one_line="How often a fake history from the fitted curve looks worse than your data.",
        text=(
            "A p-value is the probability of seeing a mismatch at least as "
            "large as the observed one, assuming the fitted model is true.  A "
            "high p-value means 'no evidence against this fit' — it is not "
            "proof that the model is correct.\n\n"
            "Textbook p-values are too optimistic here because the curve was "
            "fitted to the very data being tested.  Hydro-Freq therefore "
            "calibrates by bootstrap, showing '—' in fast select mode rather "
            "than printing a number it cannot justify."
        ),
        aliases=("pval", "pvalue", "significance", "goodnessoffit", "gof"),
        see_also=("docs/concepts.md section 5", "docs/tutorial.md"),
        related=("bootstrap", "ks", "anderson-darling", "chi-square"),
    ),
    Explanation(
        term="chi-square",
        title="Chi-square goodness-of-fit statistic",
        one_line="Compares counts in equal-probability bins, with bootstrap-calibrated p-value.",
        text=(
            "Chi-square groups observations into bins and compares how many "
            "fell in each bin with how many the fitted curve predicted.  "
            "Hydro-Freq uses equal-probability bins: the inner edges are "
            "fitted quantiles F^-1(j/k), so every bin expects n/k values.\n\n"
            "The default is ten bins, reduced only for short samples; --n-bins "
            "sets it explicitly.  Degrees of freedom are k - 1 - number of "
            "parameters (6 for a three-parameter fit with ten bins), but the "
            "reported p-value is the bootstrap one, not the textbook table "
            "value."
        ),
        aliases=("chisq", "chi2", "chisquared", "chisquaretest"),
        see_also=("docs/concepts.md section 5", "docs/spec.md"),
        related=("p-value", "n-bins", "ks", "anderson-darling"),
    ),
    Explanation(
        term="ks",
        title="Kolmogorov–Smirnov statistic",
        one_line="Largest vertical gap between sorted data and the fitted CDF.",
        text=(
            "KS measures the biggest distance between the empirical "
            "distribution (based on ranks) and the fitted CDF.  Smaller means "
            "closer agreement; it is most sensitive near the middle of the "
            "distribution.\n\n"
            "Its p-value here is bootstrap-calibrated, not from the standard "
            "KS table, because the parameters came from the same sample."
        ),
        aliases=("kolmogorovsmirnov", "kolmogorov", "ksstatistic"),
        see_also=("docs/concepts.md section 5", "docs/spec.md"),
        related=("p-value", "anderson-darling", "chi-square"),
    ),
    Explanation(
        term="anderson-darling",
        title="Anderson–Darling statistic",
        one_line="Like KS, but weighted to care more about the tails.",
        text=(
            "Anderson–Darling also compares the empirical and fitted curves, "
            "but gives extra weight to the ends of the distribution.  For "
            "flood frequency the upper tail is usually the important one, so "
            "AD often tells you more than KS does.\n\n"
            "As with KS, the p-value is calibrated by bootstrap rather than "
            "read from a textbook table."
        ),
        aliases=("ad", "andersondarling", "adstatistic"),
        see_also=("docs/concepts.md section 5", "README.md"),
        related=("p-value", "ks", "chi-square"),
    ),
    Explanation(
        term="aic",
        title="Akaike Information Criterion (AIC)",
        one_line="Rank competing fits by fit quality minus a penalty for extra parameters.",
        text=(
            "AIC rewards a high likelihood but penalises each fitted parameter, "
            "so a three-parameter model must fit noticeably better to beat a "
            "two-parameter one.  Only differences matter: ΔAIC below about 2 "
            "means the models are essentially tied; above 10 is strong "
            "evidence for the better one.\n\n"
            "AIC is filled only for MLE fits.  Hydro-Freq reports it for "
            "ranking, never as proof that a distribution is correct."
        ),
        aliases=("akaike", "akaikeinformationcriterion", "daic"),
        see_also=("docs/cheat-sheet.md", "docs/concepts.md section 8"),
        related=("bic", "mle", "select"),
    ),
    Explanation(
        term="bic",
        title="Bayesian Information Criterion (BIC)",
        one_line="Like AIC, but penalises extra parameters more strongly.",
        text=(
            "BIC compares models on likelihood with a heavier penalty that "
            "grows with sample size.  It therefore tends to prefer simpler "
            "families than AIC does.\n\n"
            "Like AIC, BIC is meaningful only for MLE fits on the same sample.  "
            "Use it as a relative ranking, not as an absolute pass/fail test."
        ),
        aliases=("bayesianinformationcriterion", "dbic"),
        see_also=("docs/concepts.md section 8", "README.md"),
        related=("aic", "mle", "select"),
    ),
    Explanation(
        term="plotting-position",
        title="Empirical plotting position",
        one_line="Probability assigned to each ranked observation before any fitting.",
        text=(
            "A plotting position turns rank i out of n into a non-exceedance "
            "probability for drawing the observed points on a frequency plot.  "
            "Hydro-Freq supports Weibull, Hazen, Cunnane and Gringorten; "
            "Weibull is the default.\n\n"
            "These points come from ranks only.  They are not the fitted CDF "
            "and must not be swapped with it.  Use --plotting-position to "
            "change the formula, or -V to see it stated in the report."
        ),
        aliases=(
            "plottingpositions", "weibull", "hazen", "cunnane", "gringorten", "empiricalposition",
        ),
        see_also=("README.md", "docs/concepts.md sections 2 and 10"),
        related=("q", "cdf", "ams"),
    ),
    Explanation(
        term="intervals",
        title="Bootstrap confidence interval",
        one_line="Range of plausible design values from the bootstrap cloud.",
        text=(
            "With --intervals, Hydro-Freq bootstraps the fit and collects each "
            "requested quantile.  The 5th and 95th percentiles of that cloud "
            "form the default 90% percentile interval; --confidence-level "
            "changes it.\n\n"
            "These are percentile intervals from our own simulation.  They "
            "are not HYFRAN intervals unless that method has been verified, "
            "and they need an explicit -n and -s to be reproducible."
        ),
        aliases=(
            "confidenceinterval", "confidenceintervals", "ci", "bootstrapinterval",
            "percentileinterval", "confidence-level", "confidencelevel",
        ),
        see_also=("docs/concepts.md section 5", "README.md"),
        related=("bootstrap", "quantile", "seed"),
    ),
    Explanation(
        term="seed",
        title="Random seed (-s)",
        one_line="Makes every bootstrap run produce the same numbers again.",
        text=(
            "The seed initialises the random generator used to create fake "
            "histories.  The same data, settings, seed and replicate count "
            "always give the same intervals and p-values.\n\n"
            "Hydro-Freq never chooses a seed for you: the default is 0 and it "
            "is recorded in the report and in saved projects.  Change it only "
            "when you deliberately want a different simulation."
        ),
        aliases=("randomseed", "randomstate", "random-seed", "seedvalue"),
        see_also=("docs/concepts.md section 9", "README.md"),
        related=("bootstrap", "fingerprint", "workers"),
    ),
    Explanation(
        term="n-bins",
        title="Chi-square bin count (--n-bins)",
        one_line="Number of equal-probability bins used by the chi-square test.",
        text=(
            "--n-bins sets how many bins the chi-square statistic uses.  The "
            "default is ten, reduced automatically only when the sample is too "
            "short to support them.\n\n"
            "Binning is explicit: an invalid request is rejected rather than "
            "silently changed.  With n values and k bins, each bin expects n/k "
            "observations under the fitted model, and degrees of freedom are "
            "k - 1 - number of parameters."
        ),
        aliases=("bins", "numberofbins", "bin count", "binning"),
        see_also=("docs/concepts.md section 5", "README.md"),
        related=("chi-square", "bootstrap"),
    ),
    Explanation(
        term="fingerprint",
        title="Analysis fingerprint",
        one_line="SHA-256 of data, settings and engine version — proves two runs are identical.",
        text=(
            "A fingerprint is a hash of the canonical dataset, every setting "
            "that changes the result, and the engine version.  If two reports "
            "have the same fingerprint, they really did use identical inputs.\n\n"
            "JSON output always includes it, and saved projects let you replay "
            "the exact analysis later.  A different fingerprint means at "
            "least one setting or value changed."
        ),
        aliases=("sha256", "hash", "fingerprints"),
        see_also=("docs/concepts.md section 9", "README.md"),
        related=("project", "seed", "workers"),
    ),
    Explanation(
        term="workers",
        title="Bootstrap workers (-w)",
        one_line="Number of CPU processes used for the slow bootstrap step; changes speed only.",
        text=(
            "-w sets how many worker processes perform bootstrap refits in "
            "select mode.  It changes how long you wait, never the result: "
            "with the same seed, results are bit-identical for every worker "
            "count.\n\n"
            "It does not turn p-values on.  Add -n to opt into calibration, "
            "then use -w to speed that step up."
        ),
        aliases=("w", "processes", "parallelism", "nworkers", "cpuworkers"),
        see_also=("README.md", "docs/concepts.md section 8"),
        related=("bootstrap", "select", "seed"),
    ),
    Explanation(
        term="select",
        title="The select command",
        one_line="Ranks all families; fast by default, with p-values explicitly off.",
        text=(
            "select fits every family with the same estimator and shows ΔAIC/"
            "ΔBIC, raw KS/AD/chi-square statistics, the GEV shape and long-return "
            "quantiles.  It never picks a winner for you.\n\n"
            "By default p-values are shown as '—' so the report takes about two "
            "seconds.  Add -n 100 (or more) for bootstrap-calibrated p-values "
            "and -w to speed that up.  When several return periods are given, "
            "families are compared only at the longest one — use analyze to "
            "see every period side by side."
        ),
        aliases=("modelselection", "selection", "selectcommand"),
        see_also=("README.md", "docs/concepts.md section 8"),
        related=("aic", "bic", "workers", "p-value"),
    ),
    Explanation(
        term="project",
        title="Saved project and replay",
        one_line="Store the data and every setting, then rerun the exact same analysis.",
        text=(
            "A project bundles the dataset (values, years, metadata) with an "
            "AnalysisConfig holding every setting that can change a result.  "
            "--save-project writes it to JSON; --project or 'project run' "
            "replays it.\n\n"
            "Combining --project with another analysis option is an error, not "
            "a silent override, so a saved decision cannot quietly change.  "
            "The fingerprint tells you whether two projects are identical."
        ),
        aliases=("projects", "replay", "saveproject", "analysisconfig"),
        see_also=("docs/concepts.md section 9", "README.md"),
        related=("fingerprint", "seed", "select"),
    ),
    Explanation(
        term="hyfran",
        title="HYFRAN comparison",
        one_line="Our recorded reference points, and exactly where we agree or differ.",
        text=(
            "The hyfran command compares our fits with results transcribed "
            "from real HYFRAN screenshots.  GEV MLE matches to the printed "
            "precision, including loc, scale and xi.\n\n"
            "Two differences are deliberate and documented: our Gumbel MLE is "
            "the exact solution with a higher likelihood than HYFRAN's "
            "printed fit, and GEV MoM uses a different moment convention.  "
            "Do not claim exact compatibility without checking all "
            "conventions."
        ),
        aliases=("hyfranreference", "reference", "hyfrancomparison"),
        see_also=("docs/decisions.md", "docs/cheat-sheet.md", "docs/tutorial.md"),
        related=("gev", "gumbel", "xi", "chi-square", "decisions"),
    ),
    Explanation(
        term="decisions",
        title="Verified decisions and HYFRAN differences",
        one_line="One canonical table: what matched, what differs, and what is a convention.",
        text=(
            "Hydro-Freq keeps one canonical table of verified results, deliberate "
            "differences and conventions. User-supplied HYFRAN screenshots were the "
            "evidence but are not redistributed; convenience hardcoded files were "
            "not used.\n\n"
            "This command prints the whole table. 'explain hyfran' prints only the "
            "rows about HYFRAN. docs/decisions.md and the generated section of "
            "docs/cheat-sheet.md come from the same source, so they cannot drift."
        ),
        aliases=("conventions", "verified", "decisiontable", "matched"),
        see_also=("docs/decisions.md", "docs/cheat-sheet.md"),
        related=("hyfran", "chi-square", "p-value", "gumbel"),
    ),
)

def _normalise(term: str) -> str:
    """Lowercase ``term`` and drop punctuation, spaces and hyphens."""
    return re.sub(r"[^a-z0-9]+", "", term.strip().lower())


_BY_KEY: dict[str, Explanation] = {}
for _entry in _TERMS:
    _BY_KEY[_normalise(_entry.term)] = _entry
    for _alias in _entry.aliases:
        _BY_KEY[_normalise(_alias)] = _entry


def all_terms() -> list[Explanation]:
    """Return every available explanation in display order."""
    return list(_TERMS)


def lookup(term: str) -> Explanation | None:
    """Resolve a term or alias, ignoring case, spaces and punctuation."""
    return _BY_KEY.get(_normalise(term))


def suggest(term: str) -> str | None:
    """Return the closest known term without ever changing the user's input."""
    close = difflib.get_close_matches(
        _normalise(term), list(_BY_KEY), n=1, cutoff=0.6
    )
    return _BY_KEY[close[0]].term if close else None


def format_index(width: int = 88, *, style: Style | None = None) -> str:
    """Render a compact list of terms and their one-line summaries."""
    s = style if style is not None else Style.plain()
    lines = [s.section("Available terms (try 'hydro-freq explain <term>'):"), ""]
    for entry in _TERMS:
        summary = textwrap.shorten(entry.one_line, width=width - 24, placeholder="...")
        lines.append(f"  {s.accent(ljust(entry.term, 20))} {summary}")
    lines.append("")
    lines.append("Aliases such as u, alpha, k and T are accepted too.")
    return "\n".join(lines)


def format_term(
    entry: Explanation, width: int = 88, *, style: Style | None = None
) -> str:
    """Render one explanation as wrapped plain text."""
    s = style if style is not None else Style.plain()
    lines = [s.title(entry.term), s.muted("=" * len(entry.term)), "", entry.title, ""]
    for paragraph in entry.text.split("\n\n"):
        lines.extend(textwrap.wrap(paragraph, width=width) or [""])
        lines.append("")
    if entry.aliases:
        lines.append("Aliases: " + ", ".join(entry.aliases))
    if entry.related:
        lines.append("Related: " + ", ".join(entry.related))
    if entry.see_also:
        lines.append("More: " + ", ".join(entry.see_also))
    return "\n".join(lines).rstrip()
