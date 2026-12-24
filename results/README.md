# Results

Each file is written by the command beside it, run from the root of the repository with `uv run` after the
[data pipeline](../data/README.md). Data S1 of the paper names the file and the command behind each figure panel.
`conv_model` and `post_checks` read only this folder.

| Result | Command | Files |
|---|---|---|
| US and non-US first versions by group, year and funder | `python -m pulse.group_rates` | `group_rates.csv`, `year_heatmap.csv` |
| Drop at the due date, day by day, and windows of other lengths | `python -m pulse.daily_step` | `daily_step.csv`, `daily_step_profile.csv`, `window_length.csv` |
| Drop at assumed due dates | `python -m pulse.shift_scan` | `shift_scan.csv` |
| Calendar-month fixed effects | `python -m pulse.season_checks` | `season_field_counts.csv`, `season_field_slope.csv` |
| Discontinuity, and due dates moved to a business day | `python -m pulse.rd_phase` | `rd_phase.csv` |
| Lunar New Year and Golden Week | `python -m pulse.holiday_check` | `holiday_check.csv` |
| Week-by-week scans, and the R01 window by field | `python -m pulse.phase_scan` | `phase_scan.csv`, `field_counts.csv`, `field_counts_slope.csv` |
| Each annual cycle on its own, and the HIV contrast | `python -m pulse.design_checks` | `design_checks.csv`, `design_checks_fields.csv` |
| Counts of HIV, intramural and linked-investigator preprints | `python -m pulse.counts` | `counts_poisson.csv` |
| Window shares with errors clustered by cycle, and the field gradient under other specifications | `python -m pulse.robustness` | `d0_cycle_clustered.csv`, `field_split_robustness.csv` |
| Links between investigators and OpenAlex authors | `python -m pulse.pi_design link` | `pi_link_audit.csv`, `pi_link_audit_strata.csv` |
| Within-investigator designs, each with 200 placebo draws | `python -m pulse.pi_design within <main\|failed_a0\|renewal\|itt> 200` | `pi_within_<design>.csv` |
| Weekly and two-week profile around the own due date | `python -m pulse.pi_design phase_profile 200` | `pi_phase_profile.csv`, `pi_phase_profile_2w.csv` |
| Event study, submissions and resubmissions pooled | `python -m pulse.pi_design events` | `pi_event_study.csv` |
| First submissions and resubmissions apart | `python -m pulse.resub_checks investigator` | `resub_events.csv` |
| Resubmission dates in the national series | `python -m pulse.resub_checks <aggregate\|kernel>` | `resub_aggregate.csv`, `resub_kernel.csv` |
| Links without preprints, R01 against R21 and R03, cycle-family fixed effects | `python -m pulse.pi_design <norxiv\|activity\|family> 100` | `pi_norxiv.csv`, `pi_activity.csv`, `pi_family.csv` |
| Across-investigator estimates | `python -m pulse.pi_design <main\|moderators>` | `pi_design_main.csv`, `pi_design_moderators.csv` |
| Simulation on the observed panel | `python -m pulse.pi_design sim` | `pi_sim_draws.csv`, `pi_sim_summary.csv` |
| Further investigator-level checks | `python -m pulse.pi_design <bymonth\|totals\|decomp\|bycycle\|adjacent>` | `pi_bymonth.csv`, `pi_totals.csv`, `pi_decomp.csv`, `pi_bycycle.csv`, `pi_adjacent.csv` |
| Funded applications by due date | `python -m pulse.pi_design duedist` | `pi_duedist.csv` |
| Share of the national rise that applicants can supply | `python -m pulse.pi_design composition` | `pi_composition.csv` |
| Individual surges summed over the due dates | `python -m pulse.conv_model` | `conv_model.csv`, `conv_pred.csv` |
| The surges moved off the due dates, and field profiles | `python -m pulse.post_checks` | `conv_falsification.csv`, `field_intercept_profile.csv`, `field_slope_by_cycles.csv`, `field_drop_two.csv` |
| Rise by field and NIH dependence | `python -m pulse.field_split` | `field_split_categories.csv` |
| Similarity to the award that followed | `python -m pulse.sim_check` | `pulse_sim_by_gap_fe.csv`, `pulse_sim_check.csv` |
| Content of pre-deadline preprints | `python -m pulse.pulse_content` | `pulse_content.csv` |
| Citations, publication and promotional language | `python -m pulse.citations` | `citations_within.csv`, `citations_publication.csv`, `citations_aggregate.csv`, `hype_lexicon.csv` |
| From preprint to journal version | `python -m pulse.shrink` | `shrink.csv` |
| Dependence of institutions on NIH | `python -m pulse.inst_dose` | `inst_dose.csv` |
| Other countries and funders | `python -m pulse.country_calendar`; `python -m pulse.funder_pulse nonus` | `country_calendar.csv`; `funder_pulse_nonUS.csv`, `funder_pulse_moving.csv` |
| Before and after March 2017 | `python -m pulse.pre2017 <analyze\|byfield>` | `pre2017.csv`, `pre2017_byfield.csv` |
| Scale, crowding and acknowledgment of the award | `python -m pulse.consequences <scale\|congestion\|ackaward>` | `consequence_scale.csv`, `consequence_congestion.csv`, `consequence_ackaward.csv` |

Some commands write more than is kept here: tables that the paper does not use, the placebo draws of the
within-investigator designs, and the sample of links drawn to check them, which lists single investigators.
