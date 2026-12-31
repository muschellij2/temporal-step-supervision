# Targets for the validation additions: the original authors' released weights, running segmentation, the Mobilise-D TVS
# free-living benchmark, and training with TVS free living. Same convention as functions.R: every function returns a
# skeleton (NA -> "TBD") when its inputs are not in analysis/cache yet.

RELEASED_MODELS <- c("released_clemson", "released_oxwalk", "clemson", "oxwalk", "combined", "all3")
ARM_LAB <- c(ARM_LAB, released_clemson = "released Clemson folds (original authors)", released_oxwalk = "released OxWalk folds (original authors)",
             stepcount_ssl = "stepcount SSL (OxWearables)", stepcount_rf = "stepcount RF (OxWearables)", eldernet = "ElderNet (gaitquality)",
             fuller_xyz_place8 = "fuller placement-8 (TVS lab in training)", fuller_xyz_place16 = "fuller placement-16 (TVS lab in training)")
FL_MODELS <- c("clemson", "oxwalk", "combined", "all3", "released_clemson", "released_oxwalk",
               "orient_xyz", "orient_xyz_vm", "orient_xyz_mirror", "orient_xyz_vm_mirror", "orient_xyz_place8", "orient_xyz_place16",
               "fuller_xyz_place8", "fuller_xyz_place16", "stepcount_ssl", "stepcount_rf")
SEG_CELLS <- c(cv_marea = "15 Hz, w 5 (0.33 s)", cv_seg_fs15_w3 = "15 Hz, w 3 (0.20 s)", cv_seg_fs30_w5 = "30 Hz, w 5 (0.17 s)",
               cv_seg_fs30_w9 = "30 Hz, w 9 (0.30 s)")

# ---------------------------------------------------------------------------------------------- released weights
load_released <- function(stamp) {
  rd <- function(name) { f <- stamp$files[basename(stamp$files) == name]; if (length(f)) read_csv(f, show_col_types = FALSE) else NULL }
  list(parity = rd("released_parity.csv"), marea = rd("marea_counts_released.csv"), tvs = rd("orient_tvs_participants_released.csv"))
}
# Held-out Clemson / OxWalk: the released fold models on their own held-out participants vs our refits in our CV.
# Different fold partitions of the same participants, so the comparison is of two held-out estimates, not a paired test.
tab_released_heldout <- function(rel, cv) {
  sk <- expand_grid(cohort = c("clemson", "oxwalk"), source = c("released (authors' folds, native recipe)", "no_marea (our CV)", "with_marea (our CV)")) %>%
    mutate(n = NA_integer_, MAPE = NA_real_, MAPE_lo = NA_real_, MAPE_hi = NA_real_, MPE = NA_real_)
  out <- list()
  if (!is.null(rel$parity)) {
    out$rel <- rel$parity %>% group_by(cohort = dataset, subject) %>% summarise(true = sum(true), mass = sum(their_pred), .groups = "drop") %>%
      add_pe() %>% mutate(source = "released (authors' folds, native recipe)")
  }
  if (!is.null(cv)) {
    out$cv <- cv %>% filter(cohort %in% c("clemson", "oxwalk")) %>% group_by(cohort, arm, subject) %>%
      summarise(true = sum(true), mass = sum(mass), .groups = "drop") %>% add_pe() %>% mutate(source = paste0(arm, " (our CV)")) %>% select(-arm)
  }
  if (!length(out)) return(sk)
  got <- bind_rows(out) %>% summ_metric(c("cohort", "source")) %>% select(cohort, source, n, MAPE, MAPE_lo, MAPE_hi, MPE)
  sk %>% select(cohort, source) %>% left_join(got, by = c("cohort", "source"))
}
tab_released_marea <- function(rel) {
  sk <- expand_grid(model = RELEASED_MODELS, scope = c("walking", "running")) %>%
    mutate(n = NA_integer_, MAPE = NA_real_, MAPE_lo = NA_real_, MAPE_hi = NA_real_, MPE = NA_real_)
  if (is.null(rel$marea)) return(sk)
  d <- rel$marea %>% filter(model %in% RELEASED_MODELS) %>% mutate(kind = if_else(str_detect(activity, "run"), "running", "walking")) %>% add_pe()
  got <- d %>% part_level(c("model", "kind")) %>% summ_metric(c("model", "kind")) %>% rename(scope = kind)
  sk %>% select(model, scope) %>% left_join(got, by = c("model", "scope"))
}
tab_released_tvs <- function(rel) {
  sk <- tibble(model = RELEASED_MODELS, n = NA_integer_, MAPE = NA_real_, MAPE_lo = NA_real_, MAPE_hi = NA_real_, MPE = NA_real_)
  if (is.null(rel$tvs)) return(sk)
  got <- rel$tvs %>% filter(model %in% RELEASED_MODELS) %>% tvs_part("bout") %>% summ_metric("model")
  sk %>% select(model) %>% left_join(got, by = "model")
}
# Spread of the 15 / 10 individual released folds (each fold alone, not the ensemble)
tab_released_folds <- function(rel) {
  if (is.null(rel$marea)) return(tibble(dataset = c("clemson", "oxwalk"), scope = NA_character_, folds = NA_integer_, MAPE_min = NA_real_, MAPE_max = NA_real_))
  rel$marea %>% filter(str_detect(model, "^released_.*_f\\d+$")) %>% mutate(dataset = str_extract(model, "clemson|oxwalk"),
    scope = if_else(str_detect(activity, "run"), "running", "walking")) %>% add_pe() %>%
    part_level(c("dataset", "model", "scope")) %>% group_by(dataset, model, scope) %>% summarise(MAPE = mean(ape), .groups = "drop") %>%
    group_by(dataset, scope) %>% summarise(folds = n(), MAPE_min = min(MAPE), MAPE_max = max(MAPE), .groups = "drop")
}

# ---------------------------------------------------------------------------------------------- running segmentation
load_seg <- function(stamp) { if (!length(stamp$files)) NULL else read_csv(stamp$files[1], show_col_types = FALSE) }
tab_seg <- function(s) {
  sk <- expand_grid(cell = unname(SEG_CELLS), arm = c("with_marea", "no_marea"), run = c(TRUE, FALSE)) %>%
    mutate(mass_pe = NA_real_, switch_pe = NA_real_, peaks_pe = NA_real_, frac_hi = NA_real_, plv = NA_real_, plv_rand = NA_real_,
           share_plv_gt_0.5 = NA_real_, bin_mae = NA_real_, bin_ref = NA_real_, f1_0.1 = NA_real_, f1_shift_0.1 = NA_real_)
  if (is.null(s)) return(sk)
  got <- s %>% filter(source %in% names(SEG_CELLS)) %>% mutate(cell = unname(SEG_CELLS[source])) %>% select(any_of(names(sk)))
  sk %>% select(cell, arm, run) %>% inner_join(got, by = c("cell", "arm", "run")) %>% bind_rows(anti_join(sk, got, by = c("cell", "arm", "run"))) %>%
    mutate(cell = factor(cell, unname(SEG_CELLS))) %>% arrange(cell, arm, desc(run)) %>% mutate(cell = as.character(cell))
}
tab_seg_zero_shot <- function(s) {
  if (is.null(s)) return(tibble(weights = "our refit", arm = MODELS3, run = TRUE, mass_pe = NA_real_, switch_pe = NA_real_, peaks_pe = NA_real_, plv = NA_real_))
  s %>% filter(str_detect(source, "^marea_probs")) %>%
    mutate(weights = if_else(source == "marea_probs_released", "released", "our refit")) %>%
    select(weights, arm, run, mass_pe, switch_pe, peaks_pe, frac_hi, plv, plv_rand, bin_mae) %>%
    arrange(weights, arm, desc(run))
}

# ---------------------------------------------------------------------------------------------- TVS free living (tvs_eval)
load_fl <- function(stamp) {
  rd <- function(name) { f <- stamp$files[basename(stamp$files) == name]; if (length(f)) read_csv(f, show_col_types = FALSE) else NULL }
  list(part = rd("summary_participants.csv"), bouts = rd("summary_bouts.csv"), align = rd("summary_align.csv"),
       drift = rd("summary_drift.csv"), contrast = rd("summary_contrasts.csv"), detect = rd("summary_detection.csv"))
}
tab_fl_models <- function(fl, session_ = "free_living", system_ = "INDIP", count = "mass_in") {
  sk <- tibble(model = FL_MODELS, in_training_tvs_lab = str_detect(FL_MODELS, "^fuller"), n = NA_integer_, MAPE = NA_real_,
               MAPE_lo = NA_real_, MAPE_hi = NA_real_, MPE = NA_real_, out_steps_per_h = NA_real_)
  if (is.null(fl$part)) return(sk)
  p <- fl$part %>% filter(session == session_, system == system_, model %in% FL_MODELS) %>%
    mutate(true = ref_steps, mass = .data[[count]], subject = id) %>% add_pe()
  out_col <- if (count == "peaks_in") "out_peaks_per_h" else "out_steps_per_h"
  got <- p %>% summ_metric("model") %>% left_join(p %>% group_by(model) %>% summarise(out_steps_per_h = median(.data[[out_col]]), .groups = "drop"), by = "model")
  sk %>% select(model, in_training_tvs_lab) %>% left_join(got %>% select(-any_of("in_training_tvs_lab")), by = "model")
}
tab_fl_cohort <- function(fl, models = c("all3", "orient_xyz_vm_mirror", "orient_xyz_place16", "released_clemson", "stepcount_ssl")) {
  if (is.null(fl$part)) return(tibble(model = models, CHF = NA_real_, COPD = NA_real_, HA = NA_real_, MS = NA_real_, PD = NA_real_, PFF = NA_real_))
  fl$part %>% filter(session == "free_living", system == "INDIP", model %in% models) %>% group_by(model, cohort) %>%
    summarise(MAPE = mean(ape_mass_in), .groups = "drop") %>% pivot_wider(names_from = cohort, values_from = MAPE)
}
tab_fl_bouts <- function(fl, models = c("all3", "orient_xyz_vm_mirror", "orient_xyz_place16", "stepcount_ssl")) {
  if (is.null(fl$bouts)) return(expand_grid(model = models, dur_bin = c("<10 s", "10-30 s", "30-60 s", ">60 s")) %>%
                                  mutate(n = NA_integer_, pe = NA_real_, cad_bias = NA_real_, cad_mae = NA_real_, plv = NA_real_))
  fl$bouts %>% filter(session == "free_living", system == "INDIP", model %in% models) %>% select(model, dur_bin, n, pe, cad_bias, cad_mae, plv)
}
tab_lab_refs <- function(fl, models = c("all3", "orient_xyz_vm_mirror", "orient_xyz_place16", "released_clemson", "stepcount_ssl")) {
  sk <- expand_grid(model = models, system = c("INDIP", "Stereophoto")) %>% mutate(n = NA_integer_, MAPE = NA_real_, MPE = NA_real_)
  if (is.null(fl$part)) return(sk)
  got <- fl$part %>% filter(session == "lab", model %in% models) %>% group_by(model, system) %>%
    summarise(n = n_distinct(id), MAPE = mean(ape_mass_in), MPE = mean(pe_mass_in), .groups = "drop")
  sk %>% select(model, system) %>% left_join(got, by = c("model", "system"))
}

# ---------------------------------------------------------------------------------------------- training with TVS free living
load_orient_fl <- function(stamp) {
  if (!length(stamp$files)) return(NULL)
  map_dfr(stamp$files, ~ read_csv(.x, show_col_types = FALSE, col_types = cols(clin = "c", .default = col_guess()))) %>%
    filter(rot == 0, mode == "full") %>% add_pe()
}
tab_orient_fl <- function(d) {
  sk <- expand_grid(protocol = c("cv", "loco_clin"), arm = c("xyz", "xyz_place16", "xyz_vm_mirror"), subset = c("TVS lab", "TVS free living")) %>%
    mutate(n = NA_integer_, MAPE = NA_real_, MAPE_lo = NA_real_, MAPE_hi = NA_real_, MPE = NA_real_)
  if (is.null(d)) return(sk)
  got <- d %>% filter(cohort %in% c("tvs", "tvs_fl")) %>% mutate(subset = if_else(cohort == "tvs", "TVS lab", "TVS free living")) %>%
    part_level(c("protocol", "arm", "subset")) %>% summ_metric(c("protocol", "arm", "subset"))
  sk %>% select(protocol, arm, subset) %>% left_join(got, by = c("protocol", "arm", "subset"))
}

# ---------------------------------------------------------------------------------------------- inline values
make_vals2 <- function(rel_held, rel_marea, rel_tvs, seg, seg0, fl_t, fl_lab, orient_fl_t) {
  v <- list()
  for (c in c("clemson", "oxwalk")) {
    v[[paste0("rel_held_", c)]] <- pick(rel_held, cohort == c, str_detect(source, "^released"), col = "MAPE")
    v[[paste0("ours_held_", c)]] <- pick(rel_held, cohort == c, str_detect(source, "^with_marea"), col = "MAPE")
    v[[paste0("ours0_held_", c)]] <- pick(rel_held, cohort == c, str_detect(source, "^no_marea"), col = "MAPE")
  }
  for (m in RELEASED_MODELS) for (s in c("walking", "running")) {
    v[[paste0("relm_", s, "_", m)]] <- pick(rel_marea, model == m, scope == s, col = "MAPE")
    v[[paste0("relm_mpe_", s, "_", m)]] <- pick(rel_marea, model == m, scope == s, col = "MPE")
  }
  for (m in RELEASED_MODELS) v[[paste0("relt_", m)]] <- pick(rel_tvs, model == m, col = "MAPE")
  base <- unname(SEG_CELLS["cv_marea"])
  for (a in c("with_marea", "no_marea")) for (k in c("mass_pe", "switch_pe", "peaks_pe", "frac_hi", "plv", "plv_rand", "share_plv_gt_0.5", "bin_mae", "bin_ref", "f1_0.1", "f1_shift_0.1")) {
    v[[paste0("seg_", a, "_", k)]] <- pick(seg, cell == base, arm == a, run, col = k)
    v[[paste0("segw_", a, "_", k)]] <- pick(seg, cell == base, arm == a, !run, col = k)
  }
  for (cl in names(SEG_CELLS)) for (k in c("mass_pe", "switch_pe", "peaks_pe", "plv")) v[[paste0("seg_", cl, "_", k)]] <- pick(seg, cell == SEG_CELLS[[cl]], arm == "with_marea", run, col = k)
  for (m in FL_MODELS) {
    v[[paste0("fl_mape_", m)]] <- pick(fl_t, model == m, col = "MAPE")
    v[[paste0("fl_mpe_", m)]] <- pick(fl_t, model == m, col = "MPE")
    v[[paste0("fl_out_", m)]] <- pick(fl_t, model == m, col = "out_steps_per_h")
  }
  v$fl_n <- suppressWarnings(max(fl_t$n, na.rm = TRUE)); if (!is.finite(v$fl_n)) v$fl_n <- NA
  for (a in c("xyz", "xyz_place16", "xyz_vm_mirror")) for (p in c("cv", "loco_clin")) for (s in c("TVS lab", "TVS free living"))
    v[[paste0("ofl_", p, "_", a, "_", if (s == "TVS lab") "lab" else "fl")]] <- pick(orient_fl_t, protocol == p, arm == a, subset == s, col = "MAPE")
  v
}

# ---------------------------------------------------------------------------------------------- the two endpoints
# Tiers, as defined in docs/free_living_benchmark.md section 9.  The distinction that matters for reading any
# table below is what the model saw of TVS: nothing (A/B/C), TVS free living fine-tuning by its authors (D),
# TVS lab + TVS free living (E, held out), or TVS lab only (F, held out).
FL_TIERS <- tibble::tribble(
  ~model,                       ~tier, ~saw,
  "clemson",                    "A",   "nothing",
  "oxwalk",                     "A",   "nothing",
  "combined",                   "A",   "nothing",
  "all3",                       "A",   "nothing",
  "orient_xyz",                 "A",   "nothing",
  "orient_xyz_vm_mirror",       "A",   "nothing",
  "orient_xyz_place8",          "A",   "nothing",
  "orient_xyz_place16",         "A",   "nothing",
  "released_clemson",           "B",   "nothing",
  "released_oxwalk",            "B",   "nothing",
  "stepcount_ssl",              "C",   "nothing",
  "stepcount_rf",               "C",   "nothing",
  "eldernet",                   "D",   "TVS free living (in sample)",
  "orient_fl_cv_xyz",           "E",   "TVS lab + free living (held out)",
  "orient_fl_cv_xyz_place16",   "E",   "TVS lab + free living (held out)",
  "orient_fl_cv_xyz_vm_mirror", "E",   "TVS lab + free living (held out)",
  "fuller_cv_xyz_place16",      "F",   "TVS lab (held out)",
  "fuller_cv_xyz_place8",       "F",   "TVS lab (held out)",
  "fuller_xyz_place16",         "F",   "TVS lab (same people)",
  "fuller_xyz_place8",          "F",   "TVS lab (same people)")

FL_LAB <- c(stepcount_ssl = "stepcount SSL", stepcount_rf = "stepcount RF", eldernet = "ElderNet (gaitquality)",
            released_clemson = "released wts, Clemson folds", released_oxwalk = "released wts, OxWalk folds",
            clemson = "clemson", oxwalk = "oxwalk", combined = "combined", all3 = "all3 (+ MAREA)",
            orient_xyz = "xyz", orient_xyz_vm_mirror = "xyz + VM + rot/mirror", orient_xyz_place8 = "xyz + place-8",
            orient_xyz_place16 = "xyz + place-16",
            orient_fl_cv_xyz = "TVS free living, xyz", orient_fl_loco_xyz = "TVS free living, xyz (leave-one-cohort-out)",
            orient_fl_cv_xyz_place16 = "TVS free living, place-16", orient_fl_cv_xyz_vm_mirror = "TVS free living, VM + rot/mirror",
            fuller_cv_xyz_place16 = "TVS lab only, place-16", fuller_cv_xyz_place8 = "TVS lab only, place-8",
            fuller_xyz_place16 = "TVS lab, same people, place-16", fuller_xyz_place8 = "TVS lab, same people, place-8")
flab <- function(x) { y <- lab(x); unname(ifelse(x %in% names(FL_LAB), FL_LAB[x], y)) }

# Both endpoints side by side.  `mass_in` counts only the steps a method reports inside an INDIP continuous
# walking period and is the pre-specified primary; `mass_all` counts every step it reports over the whole
# recording against the same reference total.  The second is the quantity a wrist step count actually delivers.
tab_fl_endpoints <- function(fl, session_ = "free_living", system_ = "INDIP", models = FL_TIERS$model) {
  sk <- FL_TIERS %>% filter(model %in% models) %>%
    mutate(n = NA_integer_, MAPE = NA_real_, MAPE_lo = NA_real_, MAPE_hi = NA_real_, MPE = NA_real_,
           MAPE_all = NA_real_, MAPE_all_lo = NA_real_, MAPE_all_hi = NA_real_, MPE_all = NA_real_, out_steps_per_h = NA_real_)
  if (is.null(fl$part)) return(sk)
  p <- fl$part %>% filter(session == session_, system == system_, model %in% models)
  if (!nrow(p)) return(sk)
  one <- function(col) p %>% mutate(true = ref_steps, mass = .data[[col]], subject = id) %>% add_pe() %>% summ_metric("model")
  a <- one("mass_in") %>% select(model, n, MAPE, MAPE_lo, MAPE_hi, MPE)
  b <- one("mass_all") %>% select(model, MAPE_all = MAPE, MAPE_all_lo = MAPE_lo, MAPE_all_hi = MAPE_hi, MPE_all = MPE)
  o <- p %>% group_by(model) %>% summarise(out_steps_per_h = median(out_steps_per_h), .groups = "drop")
  sk %>% select(model, tier, saw) %>% left_join(a, by = "model") %>% left_join(b, by = "model") %>%
    left_join(o, by = "model") %>% arrange(tier, MAPE_all)
}

# The matched held-out contrast: the same recipe, the same CV folds, the same participants, with and without
# TVS free living in training.  Paired over participants scored by both arms; CI from a paired participant
# bootstrap, so it is a within-participant difference and not two independent means differenced.
MATCH_PAIRS <- list(place16 = c(with = "orient_fl_cv_xyz_place16", without = "fuller_cv_xyz_place16"))
tab_fl_matched <- function(fl, pairs = MATCH_PAIRS, n_boot = 2000) {
  cells <- expand_grid(pair = names(pairs), session = c("free_living", "lab"),
                       endpoint = c("in bouts", "whole recording"))
  sk <- cells %>% mutate(n = NA_integer_, without = NA_real_, with = NA_real_, diff = NA_real_,
                         diff_lo = NA_real_, diff_hi = NA_real_)
  if (is.null(fl$part)) return(sk)
  got <- pmap_dfr(cells, function(pair, session, endpoint) {
    col <- if (endpoint == "in bouts") "ape_mass_in" else "ape_mass_all"
    d <- fl$part %>% filter(.data$session == !!session, system == "INDIP", model %in% pairs[[pair]]) %>%
      mutate(arm = if_else(model == pairs[[pair]][["with"]], "with", "without")) %>%
      select(id, arm, val = all_of(col)) %>% pivot_wider(names_from = arm, values_from = val) %>%
      filter(!is.na(with), !is.na(without))
    if (!nrow(d)) return(tibble(pair = pair, session = session, endpoint = endpoint, n = NA_integer_,
                                without = NA_real_, with = NA_real_, diff = NA_real_, diff_lo = NA_real_, diff_hi = NA_real_))
    set.seed(1)
    bs <- replicate(n_boot, { i <- sample(nrow(d), nrow(d), TRUE); mean(d$without[i] - d$with[i]) })
    tibble(pair = pair, session = session, endpoint = endpoint, n = nrow(d), without = mean(d$without),
           with = mean(d$with), diff = mean(d$without - d$with),
           diff_lo = unname(quantile(bs, .025)), diff_hi = unname(quantile(bs, .975)))
  })
  got
}

# ---------------------------------------------------------------------------------------------- running, every method
# One row per method: the median percentage error per MAREA recording, for walking and for running, so the
# walking column says the method works at all and the running column says what it does when the cadence rises.
load_clip <- function(stamp) if (length(stamp$files)) read_csv(stamp$files[1], show_col_types = FALSE) else NULL
tab_clip_bias <- function(d, clips = c(5, 11, 30, 60)) {
  # Same aggregation as analysis/clip_length_bias.py: median window error within a subject, then median over
  # subjects, and the penalty is that median minus the same quantity for the uncut recording.
  if (is.null(d)) return(tibble(method = MODELS3, clip_5 = NA_real_, clip_11 = NA_real_, clip_30 = NA_real_, clip_60 = NA_real_))
  per <- d %>% group_by(method, clip_s, subject) %>% summarise(pe = median(pe), .groups = "drop") %>%
    group_by(method, clip_s) %>% summarise(pe = median(pe), .groups = "drop")
  whole <- per %>% filter(clip_s > 900) %>% select(method, pe_whole = pe)
  per %>% filter(clip_s %in% clips) %>% left_join(whole, by = "method") %>%
    mutate(penalty = pe - pe_whole) %>% select(method, clip_s, penalty) %>%
    pivot_wider(names_from = clip_s, values_from = penalty, names_prefix = "clip_")
}

# ---------------------------------------------------------------------------------------------- running, every method
RUN_LAB <- c(stepcount_ssl = "stepcount SSL", stepcount_rf = "stepcount RF", with_marea = "U-Net, running in training",
             eldernet = "ElderNet (walk filter off, heads forced)", clemson = "U-Net clemson", combined = "U-Net combined",
             oxwalk = "U-Net oxwalk", all3 = "U-Net all3")
RUN_ORDER <- c("stepcount_ssl", "with_marea", "eldernet", "clemson", "combined", "stepcount_rf", "oxwalk")
load_run_cad <- function(stamp) if (length(stamp$files)) read_csv(stamp$files[1], show_col_types = FALSE) else NULL

# Cadence rather than counts, because cadence is comparable across recordings of different length and is the
# quantity the failure is about: what each method reports as the true tempo rises past walking.
tab_running_methods <- function(d) {
  if (is.null(d)) return(tibble(method = RUN_ORDER, n_walk = NA_integer_, walk_pe = NA_real_,
                                n_run = NA_integer_, run_pe = NA_real_, run_cad = NA_real_, run_true = NA_real_))
  d %>% filter(method %in% RUN_ORDER) %>% mutate(pe = 100 * (pred / true - 1)) %>%
    group_by(method) %>%
    summarise(n_walk = sum(!run), walk_pe = median(pe[!run]),
              n_run = sum(run), run_pe = median(pe[run]),
              run_cad = median(pred[run]), run_true = median(true[run]), .groups = "drop") %>%
    mutate(method = factor(method, RUN_ORDER)) %>% arrange(method) %>% mutate(method = as.character(method))
}

# ---------------------------------------------------------------------------------------------- inline values, benchmark
load_cov <- function(stamp) if (length(stamp$files)) read_csv(stamp$files[1], show_col_types = FALSE) else NULL

make_vals3 <- function(endp, endp_lab, match, clipt, runm, det = NULL, contr = NULL, rob = NULL,
                       cov = NULL, flpart = NULL, gait = NULL, slope = NULL, cadcorr = NULL) {
  v <- list()
  key <- c("all3", "orient_xyz_place16", "released_clemson", "released_oxwalk", "stepcount_ssl", "stepcount_rf",
           "eldernet", "orient_fl_cv_xyz", "orient_fl_cv_xyz_place16", "orient_fl_cv_xyz_vm_mirror",
           "fuller_cv_xyz_place16", "fuller_cv_xyz_place8")
  for (m in key) {
    v[[paste0("e_in_", m)]]   <- pick(endp, model == m, col = "MAPE")
    v[[paste0("e_all_", m)]]  <- pick(endp, model == m, col = "MAPE_all")
    v[[paste0("e_mpe_in_", m)]]  <- pick(endp, model == m, col = "MPE")
    v[[paste0("e_mpe_all_", m)]] <- pick(endp, model == m, col = "MPE_all")
    v[[paste0("e_out_", m)]]  <- pick(endp, model == m, col = "out_steps_per_h")
    v[[paste0("l_in_", m)]]   <- pick(endp_lab, model == m, col = "MAPE")
    v[[paste0("l_all_", m)]]  <- pick(endp_lab, model == m, col = "MAPE_all")
  }
  v[["e_n"]] <- pick(endp, model == "all3", col = "n")
  for (s in c("free_living", "lab")) for (e in c("in bouts", "whole recording")) {
    tag <- paste0("m_", if (s == "free_living") "fl" else "lab", "_", if (e == "in bouts") "in" else "all")
    for (k in c("n", "without", "with", "diff", "diff_lo", "diff_hi"))
      v[[paste0(tag, "_", k)]] <- pick(match, session == s, endpoint == e, col = k)
  }
  for (m in MODELS3) for (k in c("clip_5", "clip_11")) v[[paste0("cl_", m, "_", sub("clip_", "", k))]] <- pick(clipt, method == m, col = k)
  for (k in c("clip_5", "clip_11")) v[[paste0("cl_all3_", sub("clip_", "", k))]] <- pick(clipt, method == "all3", col = k)
  for (m in RUN_ORDER) {
    v[[paste0("r_run_", m)]]  <- pick(runm, method == m, col = "run_pe")
    v[[paste0("r_walk_", m)]] <- pick(runm, method == m, col = "walk_pe")
    v[[paste0("r_cad_", m)]]  <- pick(runm, method == m, col = "run_cad")
  }
  if (!is.null(det)) {
    for (m in DETECT_MODELS) for (k in c("sens", "spec", "bal_acc"))
      v[[paste0("d_", k, "_", m)]] <- pick(det, model == m, col = k)
    # NB the detection file's walk_s/rest_s span only the units detection was evaluated on
    # (246.1 h), which is not the recording total. The hours quoted in the text come from the
    # participant summary below, the same source every count in the paper is scored against.
    v[["d_h_detect"]] <- pick(det, model == FL_SOTA, col = "h_total")
  }
  if (!is.null(flpart)) {
    q <- flpart %>% filter(session == "free_living", system == "INDIP", model == FL_SOTA)
    v[["h_bout"]]  <- sum(q$bout_s) / 3600
    v[["h_out"]]   <- sum(q$out_s) / 3600
    v[["h_total"]] <- (sum(q$bout_s) + sum(q$out_s)) / 3600
    v[["h_out_pc"]] <- 100 * sum(q$out_s) / (sum(q$bout_s) + sum(q$out_s))
  }
  if (!is.null(cov)) {
    u <- cov %>% group_by(id) %>% summarise(gap = max(gap_max_s), span = max(span_frac), .groups = "drop")
    v[["cov_n"]]        <- nrow(u)
    v[["cov_gap10_n"]]  <- sum(u$gap > 600, na.rm = TRUE)
    v[["cov_gap_med"]]  <- median(u$gap, na.rm = TRUE)
    v[["cov_span_med"]] <- 100 * median(u$span, na.rm = TRUE)
  }
  if (!is.null(contr)) for (m in CONTRAST_MODELS) for (st in c("MAPE", "MAPE_all"))
    for (k in c("delta", "lo", "hi"))
      v[[paste0("c_", if (st == "MAPE") "in" else "all", "_", k, "_", m)]] <-
        pick(contr, model == m, stat == st, col = k)
  if (!is.null(rob)) for (pr in names(ROBUST_PAIRS)) for (i in seq_along(ROBUST_VIEWS)) {
    vw <- ROBUST_VIEWS[i]
    for (k in c("a_in", "b_in", "a_all", "b_all", "n"))
      v[[paste0("rb_", pr, i, "_", k)]] <- pick(rob, pair == pr, view == vw, col = k)
  }
  if (!is.null(gait)) {
    lv <- c(fl = "free living, per participant", lab = "lab, per 10 s window",
            ref = "lab reference check (INDIP vs stereophoto)")
    ms <- c(sp = "gait speed (m/s)", cad = "cadence (steps/min)", sl = "stride length (m)")
    for (a in names(lv)) for (b in names(ms)) for (k in c("n", "mae", "bias", "mape", "icc"))
      v[[paste0("g_", a, "_", b, "_", k)]] <- pick(gait, level == lv[[a]], measure == ms[[b]], col = k)
  }
  if (!is.null(slope)) for (k in c("n", "slope_med", "slope_q1", "slope_q3"))
    v[[paste0("g_", k)]] <- slope[[k]][1]
  if (!is.null(cadcorr)) for (sb in c(run = "running units", all = "all units"))
    for (k in c("n", "rho", "rho_lo", "rho_hi", "r")) {
      nm <- names(which(c(run = "running units", all = "all units") == sb))
      v[[paste0("cc_", nm, "_", k)]] <- pick(cadcorr, subset == sb, col = k)
    }
  v
}

# ---------------------------------------------------------------------------------------- the endpoint contrast (3.4)
# Everything below exists because the endpoint claim has to survive three attacks, not one: the
# comparator being the state of the art rather than a weak method, the metric not manufacturing the
# reversal, and the reference's coverage not driving it. Each is computed here rather than quoted,
# so a change upstream moves the paper instead of silently contradicting it.

FL_SOTA <- "stepcount_ssl"

# Mean per-participant sensitivity/specificity on walking detection. Equal balanced accuracy with
# opposite sens/spec is the mechanism behind the inversion: the in-bout endpoint scores only the
# seconds the reference calls walking, so it cannot see a method's false positives at all.
DETECT_MODELS <- c("orient_fl_cv_xyz", "orient_fl_cv_xyz_place16", "orient_fl_cv_xyz_vm_mirror",
                   "stepcount_ssl", "stepcount_rf", "eldernet")
tab_fl_detect <- function(fl, models = DETECT_MODELS) {
  sk <- tibble(model = models, n = NA_integer_, sens = NA_real_, spec = NA_real_, bal_acc = NA_real_,
               h_walk = NA_real_, h_rest = NA_real_, h_total = NA_real_)
  if (is.null(fl$detect)) return(sk)
  got <- fl$detect %>% filter(model %in% models) %>% group_by(model) %>%
    summarise(n = n(), sens = mean(sens), spec = mean(spec), bal_acc = mean(bal_acc),
              h_walk = sum(walk_s) / 3600, h_rest = sum(rest_s) / 3600, .groups = "drop") %>%
    mutate(h_total = h_walk + h_rest)
  sk %>% select(model) %>% left_join(got, by = "model")
}

# Paired participant-bootstrap contrasts against the state of the art, both endpoints. A claim that
# a method beats the field in bouts and loses over the recording is only worth making against the
# best available comparator, so the reference is stepcount SSL and not the weakest entrant.
CONTRAST_MODELS <- c("orient_fl_cv_xyz", "orient_fl_loco_xyz", "orient_fl_cv_xyz_place16",
                     "orient_fl_cv_xyz_vm_mirror", "stepcount_rf", "eldernet")
tab_fl_contrast <- function(fl, models = CONTRAST_MODELS, ref = FL_SOTA) {
  sk <- expand_grid(model = models, stat = c("MAPE", "MAPE_all")) %>%
    mutate(delta = NA_real_, lo = NA_real_, hi = NA_real_)
  if (is.null(fl$contrast)) return(sk)
  got <- fl$contrast %>%
    filter(session == "free_living", system == "INDIP", vs == ref,
           model %in% models, stat %in% c("MAPE", "MAPE_all")) %>%
    select(model, stat, delta, lo, hi)
  sk %>% select(model, stat) %>% left_join(got, by = c("model", "stat"))
}

# Symmetric percentage error. MAPE is unbounded above and capped at 100 below, so it punishes an
# overcount harder than an equal-sized undercount -- and the whole-recording endpoint is where the
# overcounting happens. If a rank reversal is an artefact of that asymmetry it will not survive here.
smape <- function(est, ref) 200 * abs(est - ref) / (est + ref)

# Pairs whose ordering is claimed to invert between endpoints. `sota` is the claim the paper makes;
# `prior` is the pair an earlier draft led with, kept so the table shows which survives and which
# does not rather than quietly dropping the one that fails.
ROBUST_PAIRS <- list(sota  = c(a = "orient_fl_cv_xyz",           b = "stepcount_ssl"),
                     prior = c(a = "orient_fl_cv_xyz_vm_mirror", b = "stepcount_rf"))
ROBUST_VIEWS <- c("MAPE", "symmetric error", "MAPE, reference span >= 90%")

tab_fl_robust <- function(fl, cov = NULL, pairs = ROBUST_PAIRS, views = ROBUST_VIEWS, min_span = 0.9) {
  cells <- expand_grid(pair = names(pairs), view = views)
  sk <- cells %>% mutate(n = NA_integer_, a_in = NA_real_, b_in = NA_real_,
                         a_all = NA_real_, b_all = NA_real_, reverses = NA)
  if (is.null(fl$part)) return(sk)
  keep <- if (!is.null(cov)) cov %>% filter(span_frac >= min_span) %>% pull(id) %>% unique() else NULL
  got <- pmap_dfr(cells, function(pair, view) {
    a <- pairs[[pair]][["a"]]; b <- pairs[[pair]][["b"]]
    p <- fl$part %>% filter(session == "free_living", system == "INDIP", model %in% c(a, b))
    if (grepl("span", view)) {
      if (is.null(keep)) return(tibble(pair = pair, view = view, n = NA_integer_, a_in = NA_real_,
                                       b_in = NA_real_, a_all = NA_real_, b_all = NA_real_, reverses = NA))
      p <- p %>% filter(id %in% keep)
    }
    err <- function(col) if (view == "symmetric error") smape(p[[col]], p$ref_steps)
                         else 100 * abs(p[[col]] - p$ref_steps) / p$ref_steps
    m <- p %>% mutate(e_in = err("mass_in"), e_all = err("mass_all")) %>% group_by(model) %>%
      summarise(e_in = mean(e_in, na.rm = TRUE), e_all = mean(e_all, na.rm = TRUE), .groups = "drop")
    g <- function(col, mod) { x <- m[[col]][m$model == mod]; if (length(x)) x[1] else NA_real_ }
    tibble(pair = pair, view = view, n = n_distinct(p$id),
           a_in = g("e_in", a), b_in = g("e_in", b), a_all = g("e_all", a), b_all = g("e_all", b),
           reverses = sign(g("e_in", a) - g("e_in", b)) != sign(g("e_all", a) - g("e_all", b)))
  })
  sk %>% select(pair, view) %>% left_join(got, by = c("pair", "view"))
}

# ---------------------------------------------------------------------------
# ElderNet gait measures (supplement).  These numbers are an IN-SAMPLE ceiling:
# ElderNet was fine-tuned by its authors on TVS free living and the test split
# is not published, so most of these participants were in its training data.
# They bound what a gait-specific head can deliver, not what it generalises to.

# ICC(2,1): two-way random effects, absolute agreement, single measurement.
icc21 <- function(a, b) {
  ok <- is.finite(a) & is.finite(b); a <- a[ok]; b <- b[ok]
  n <- length(a); if (n < 3) return(NA_real_)
  m <- cbind(a, b); k <- 2
  gm <- mean(m); rm_ <- rowMeans(m); cm <- colMeans(m)
  msr <- k * sum((rm_ - gm)^2) / (n - 1)
  msc <- n * sum((cm - gm)^2) / (k - 1)
  mse <- (sum((m - gm)^2) - (n - 1) * msr - (k - 1) * msc) / ((n - 1) * (k - 1))
  (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
}

agree <- function(ref, pred, measure, level) {
  ok <- is.finite(ref) & is.finite(pred); ref <- ref[ok]; pred <- pred[ok]
  tibble(level = level, measure = measure, n = length(ref),
         mae = mean(abs(pred - ref)), bias = mean(pred - ref),
         mape = median(100 * abs(pred - ref) / ref), icc = icc21(ref, pred))
}

ELDER_DIR <- file.path(CACHE, "eldernet_tvs")

# Stamp so the pipeline re-runs when the ElderNet cache changes.
elder_stamp <- function() {
  f <- c(file.path(ELDER_DIR, "participants.csv"),
         list.files(file.path(ELDER_DIR, "per_participant"), "_lab_(windows|ref)\\.csv\\.gz$", full.names = TRUE))
  f <- f[file.exists(f)]
  if (!length(f)) return("missing")
  paste0(length(f), ":", sum(file.size(f)))
}

tab_elder_gait <- function(stamp = NULL, min_cov = 0.8) {
  sk <- expand_grid(level = c("free living, per participant", "lab, per 10 s window",
                              "lab reference check (INDIP vs stereophoto)"),
                    measure = c("gait speed (m/s)", "cadence (steps/min)", "stride length (m)")) %>%
    mutate(n = NA_integer_, mae = NA_real_, bias = NA_real_, mape = NA_real_, icc = NA_real_)
  pf <- file.path(ELDER_DIR, "participants.csv")
  if (!file.exists(pf)) return(sk)
  out <- list()

  # (a) free living, participant level: gaitquality end to end vs INDIP.
  p <- suppressMessages(readr::read_csv(pf, show_col_types = FALSE))
  lv <- "free living, per participant"
  out <- c(out, list(agree(p$ref_speed, p$e2e_speed, "gait speed (m/s)", lv),
                     agree(p$ref_cadence, p$e2e_cadence, "cadence (steps/min)", lv),
                     agree(p$ref_stride_length, p$e2e_stride_length, "stride length (m)", lv)))

  # (b) lab, window level: ElderNet vs stereophotogrammetry, a reference INDIP
  #     does not supply and that is independent of the free-living pipeline.
  wf <- list.files(file.path(ELDER_DIR, "per_participant"), "_lab_windows\\.csv\\.gz$", full.names = TRUE)
  if (length(wf)) {
    w <- suppressMessages(purrr::map_dfr(wf, readr::read_csv, show_col_types = FALSE,
                                         col_types = readr::cols(.default = readr::col_guess()))) %>%
      filter(is.finite(coverage), coverage >= min_cov)
    lv <- "lab, per 10 s window"
    out <- c(out, list(agree(w$ref_speed, w$pred_gait_speed, "gait speed (m/s)", lv),
                       agree(w$ref_cadence, w$pred_cadence, "cadence (steps/min)", lv),
                       agree(w$ref_stride_length, w$pred_stride_length, "stride length (m)", lv)))
  }

  # (c) how good is the reference itself?  INDIP against stereophoto on the same trials.
  rf <- list.files(file.path(ELDER_DIR, "per_participant"), "_lab_ref\\.csv\\.gz$", full.names = TRUE)
  if (length(rf)) {
    r <- suppressMessages(purrr::map_dfr(rf, readr::read_csv, show_col_types = FALSE))
    lv <- "lab reference check (INDIP vs stereophoto)"
    out <- c(out, list(agree(r$stereo_speed, r$indip_speed, "gait speed (m/s)", lv),
                       agree(r$stereo_cadence, r$indip_cadence, "cadence (steps/min)", lv),
                       agree(r$stereo_stride_length, r$indip_stride_length, "stride length (m)", lv)))
  }
  got <- bind_rows(out)
  sk %>% select(level, measure) %>% left_join(got, by = c("level", "measure"))
}

# Does ElderNet track speed *within* a person, even where the absolute level is
# biased?  Slope of predicted on reference speed per participant, lab windows,
# for people who actually varied their speed.  1 = tracks change fully.
elder_slope <- function(stamp = NULL, min_cov = 0.8, min_win = 5, min_sd = 0.1) {
  wf <- list.files(file.path(ELDER_DIR, "per_participant"), "_lab_windows\\.csv\\.gz$", full.names = TRUE)
  if (!length(wf)) return(tibble(n = NA_integer_, slope_med = NA_real_, slope_q1 = NA_real_, slope_q3 = NA_real_))
  w <- suppressMessages(purrr::map_dfr(wf, function(f) {
    d <- readr::read_csv(f, show_col_types = FALSE)
    d$pid <- sub("_lab_windows\\.csv\\.gz$", "", basename(f)); d
  })) %>% filter(is.finite(coverage), coverage >= min_cov,
                 is.finite(ref_speed), is.finite(pred_gait_speed))
  s <- w %>% group_by(pid) %>%
    filter(n() >= min_win, sd(ref_speed) > min_sd) %>%
    summarise(slope = stats::coef(stats::lm(pred_gait_speed ~ ref_speed))[2], .groups = "drop") %>%
    filter(is.finite(slope))
  tibble(n = nrow(s), slope_med = median(s$slope),
         slope_q1 = unname(quantile(s$slope, 0.25)), slope_q3 = unname(quantile(s$slope, 0.75)))
}

# ElderNet's cadence inversion, as a number rather than a hardcoded one.  Over the
# *running* units the rank correlation between reported and true cadence is strongly
# negative; over all units it is weakly positive, because the walking units are on the
# rising limb.  Reporting the running figure alone would hide that, so return both.
elder_cad_corr <- function(stamp = NULL, model = "eldernet", B = 2000, seed = 7) {
  f <- file.path(CACHE, "running_cadence.csv")
  sk <- tibble(subset = c("running units", "all units"), n = NA_integer_,
               rho = NA_real_, rho_lo = NA_real_, rho_hi = NA_real_, r = NA_real_)
  if (!file.exists(f)) return(sk)
  d <- suppressMessages(readr::read_csv(f, show_col_types = FALSE)) %>%
    filter(method == model, is.finite(true), is.finite(pred)) %>%
    mutate(run = as.character(run) %in% c("True", "TRUE"))
  one <- function(x, lab) {
    if (nrow(x) < 4) return(tibble(subset = lab, n = nrow(x), rho = NA_real_, rho_lo = NA_real_,
                                   rho_hi = NA_real_, r = NA_real_))
    set.seed(seed)
    subj <- unique(x$subject)
    bs <- replicate(B, {
      s <- sample(subj, length(subj), replace = TRUE)
      y <- purrr::map_dfr(s, ~ x[x$subject == .x, ])
      if (nrow(y) < 4 || sd(y$true) == 0 || sd(y$pred) == 0) NA_real_
      else suppressWarnings(stats::cor(y$true, y$pred, method = "spearman"))
    })
    tibble(subset = lab, n = nrow(x),
           rho = stats::cor(x$true, x$pred, method = "spearman"),
           rho_lo = unname(quantile(bs, 0.025, na.rm = TRUE)),
           rho_hi = unname(quantile(bs, 0.975, na.rm = TRUE)),
           r = stats::cor(x$true, x$pred))
  }
  got <- bind_rows(one(d %>% filter(run), "running units"), one(d, "all units"))
  sk %>% select(subset) %>% left_join(got, by = "subset")
}
