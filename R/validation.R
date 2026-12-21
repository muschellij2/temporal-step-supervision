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
  if (is.null(s)) return(tibble(arm = MODELS3, run = TRUE, mass_pe = NA_real_, switch_pe = NA_real_, peaks_pe = NA_real_, plv = NA_real_))
  s %>% filter(str_detect(source, "^marea_probs")) %>% select(arm, run, mass_pe, switch_pe, peaks_pe, frac_hi, plv, plv_rand, bin_mae)
}

# ---------------------------------------------------------------------------------------------- TVS free living (tvs_eval)
load_fl <- function(stamp) {
  rd <- function(name) { f <- stamp$files[basename(stamp$files) == name]; if (length(f)) read_csv(f, show_col_types = FALSE) else NULL }
  list(part = rd("summary_participants.csv"), bouts = rd("summary_bouts.csv"), align = rd("summary_align.csv"), drift = rd("summary_drift.csv"))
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
