# Benchmark and verification scenarios. `make list-scenarios` for the lists.

SCENARIO_NAMES := quick single chessboard gradient random photos square wide tall \
                  compound-small compound-medium compound-large

# Dashed names like compound-small map to SCENARIO_compound_small (make
# variables can't contain dashes).
scen_var = SCENARIO_$(subst -,_,$(1))

SCENARIO_quick  = $(PATTERNS_DIR)/random_uniform_256x256.png
SCENARIO_single = $(BENCH_DIR)/natural_10000x10000.png

SCENARIO_chessboard = \
    $(PATTERNS_DIR)/chessboard_32_1024x1024.png \
    $(PATTERNS_DIR)/chessboard_32_1182x887.png \
    $(PATTERNS_DIR)/chessboard_32_887x1182.png \
    $(PATTERNS_DIR)/chessboard_32_1365x768.png \
    $(PATTERNS_DIR)/chessboard_32_768x1365.png \
    $(PATTERNS_DIR)/chessboard_32_2048x512.png \
    $(PATTERNS_DIR)/chessboard_32_512x2048.png

SCENARIO_gradient = \
    $(PATTERNS_DIR)/gradient_h_1024x1024.png \
    $(PATTERNS_DIR)/gradient_h_1182x887.png \
    $(PATTERNS_DIR)/gradient_h_887x1182.png \
    $(PATTERNS_DIR)/gradient_h_1365x768.png \
    $(PATTERNS_DIR)/gradient_h_768x1365.png \
    $(PATTERNS_DIR)/gradient_h_2048x512.png \
    $(PATTERNS_DIR)/gradient_h_512x2048.png

SCENARIO_random = \
    $(PATTERNS_DIR)/random_uniform_1024x1024.png \
    $(PATTERNS_DIR)/random_uniform_1182x887.png \
    $(PATTERNS_DIR)/random_uniform_887x1182.png \
    $(PATTERNS_DIR)/random_uniform_1365x768.png \
    $(PATTERNS_DIR)/random_uniform_768x1365.png \
    $(PATTERNS_DIR)/random_uniform_2048x512.png \
    $(PATTERNS_DIR)/random_uniform_512x2048.png

SCENARIO_photos = \
    $(PHOTOS_DIR)/mountain_2048x2048.png \
    $(PHOTOS_DIR)/city_2048x2048.png \
    $(PHOTOS_DIR)/forest_2048x2048.png \
    $(PHOTOS_DIR)/portrait_2048x2048.png \
    $(PHOTOS_DIR)/ocean_2048x2048.png \
    $(PHOTOS_DIR)/street_2048x2048.png \
    $(PHOTOS_DIR)/building_2048x2048.png \
    $(PHOTOS_DIR)/sunset_2048x2048.png

SCENARIO_square = \
    $(PATTERNS_DIR)/chessboard_32_1024x1024.png \
    $(PATTERNS_DIR)/gradient_h_1024x1024.png \
    $(PATTERNS_DIR)/random_uniform_1024x1024.png \
    $(PHOTOS_DIR)/mountain_2048x2048.png \
    $(PHOTOS_DIR)/forest_2048x2048.png \
    $(CROPS_DIR)/crop_512x512.png \
    $(CROPS_DIR)/crop_2048x2048.png \
    $(BENCH_DIR)/natural_10000x10000.png

SCENARIO_wide = \
    $(PATTERNS_DIR)/chessboard_32_2048x512.png \
    $(PATTERNS_DIR)/gradient_h_2048x512.png \
    $(PATTERNS_DIR)/random_uniform_2048x512.png \
    $(PHOTOS_DIR)/mountain_4096x1024.png \
    $(PHOTOS_DIR)/forest_4096x1024.png \
    $(CROPS_DIR)/crop_1024x256.png \
    $(CROPS_DIR)/crop_2048x512.png \
    $(BENCH_DIR)/natural_20000x5000.png

SCENARIO_tall = \
    $(PATTERNS_DIR)/chessboard_32_512x2048.png \
    $(PATTERNS_DIR)/gradient_h_512x2048.png \
    $(PATTERNS_DIR)/random_uniform_512x2048.png \
    $(PHOTOS_DIR)/mountain_1024x4096.png \
    $(PHOTOS_DIR)/forest_1024x4096.png \
    $(CROPS_DIR)/crop_256x1024.png \
    $(CROPS_DIR)/crop_512x2048.png \
    $(BENCH_DIR)/natural_5000x20000.png

SCENARIO_compound_small = \
    $(CROPS_DIR)/crop_512x512.png \
    $(PHOTOS_DIR)/mountain_2048x2048.png \
    $(BENCH_DIR)/natural_10000x10000.png

SCENARIO_compound_medium = \
    $(CROPS_DIR)/crop_256x256.png \
    $(CROPS_DIR)/crop_1024x1024.png \
    $(PATTERNS_DIR)/chessboard_32_1024x1024.png \
    $(PATTERNS_DIR)/gradient_h_1024x1024.png \
    $(PATTERNS_DIR)/random_uniform_1024x1024.png \
    $(PHOTOS_DIR)/mountain_2048x2048.png \
    $(PHOTOS_DIR)/forest_2048x2048.png \
    $(PHOTOS_DIR)/ocean_2048x2048.png \
    $(BENCH_DIR)/natural_10000x10000.png \
    $(BENCH_DIR)/natural_13333x7500.png \
    $(BENCH_DIR)/natural_20000x5000.png \
    $(BENCH_DIR)/natural_5000x20000.png

SCENARIO_compound_large = $(SCENARIO_compound_medium) \
    $(PATTERNS_DIR)/white_1024x1024.png \
    $(PATTERNS_DIR)/black_1024x1024.png \
    $(PATTERNS_DIR)/chessboard_8_1024x1024.png \
    $(PATTERNS_DIR)/chessboard_128_1024x1024.png \
    $(PATTERNS_DIR)/stripes_h_16_1024x1024.png \
    $(PATTERNS_DIR)/stripes_v_16_1024x1024.png \
    $(PATTERNS_DIR)/diagonal_stripes_16_1024x1024.png \
    $(PATTERNS_DIR)/radial_gradient_1024x1024.png \
    $(PATTERNS_DIR)/concentric_circles_1024x1024.png \
    $(PATTERNS_DIR)/sinusoidal_1024x1024.png \
    $(PATTERNS_DIR)/gaussian_noise_1024x1024.png \
    $(PATTERNS_DIR)/bimodal_1024x1024.png \
    $(PATTERNS_DIR)/salt_pepper_1024x1024.png \
    $(PHOTOS_DIR)/city_2048x2048.png \
    $(PHOTOS_DIR)/portrait_2048x2048.png \
    $(PHOTOS_DIR)/street_2048x2048.png \
    $(PHOTOS_DIR)/sunset_2048x2048.png \
    $(PHOTOS_DIR)/building_2048x2048.png \
    $(PHOTOS_DIR)/snow_2048x2048.png \
    $(PHOTOS_DIR)/beach_2048x2048.png \
    $(BENCH_DIR)/natural_11547x8660.png \
    $(BENCH_DIR)/natural_8660x11547.png \
    $(BENCH_DIR)/natural_7500x13333.png

BENCH_TARGETS := $(addprefix run-bench-scenario-,$(SCENARIO_NAMES))
ITK_TARGETS   := $(addprefix run-itk-scenario-,$(SCENARIO_NAMES))

# Static pattern rules — plain pattern rules don't fire on phony targets.
$(BENCH_TARGETS): run-bench-scenario-%: $(BENCH_TARGET)
	@echo
	@echo ">>> $*"
	@for img in $($(call scen_var,$*)); do \
	    echo; echo "=== $$img ==="; \
	    ./$(BENCH_TARGET) "$$img" || exit 1; \
	done

$(ITK_TARGETS): run-itk-scenario-%: $(VERIFY_TARGET) | $(OUTPUT_DIR)
	@echo
	@echo ">>> $* (ITK)"
	@for img in $($(call scen_var,$*)); do \
	    echo; echo "=== $$img ==="; \
	    ./$(VERIFY_TARGET) "$$img" $(OUTPUT_DIR) $(AHE_R) $(AHE_G) || exit 1; \
	done

# `make run-bench-scenario foo` dispatches to run-bench-scenario-foo.
# Bare scenario names need to be no-op goals so the second word doesn't fail.
$(SCENARIO_NAMES):
	@:

run-bench-scenario:
	$(eval N := $(filter-out $@,$(MAKECMDGOALS)))
	@if [ -z "$(N)" ] || [ -z "$($(call scen_var,$(N)))" ]; then \
	    echo "usage: make $@ <name>; names: $(SCENARIO_NAMES)"; exit 2; fi
	@$(MAKE) --no-print-directory run-bench-scenario-$(N)

run-itk-scenario:
	$(eval N := $(filter-out $@,$(MAKECMDGOALS)))
	@if [ -z "$(N)" ] || [ -z "$($(call scen_var,$(N)))" ]; then \
	    echo "usage: make $@ <name>; names: $(SCENARIO_NAMES)"; exit 2; fi
	@$(MAKE) --no-print-directory run-itk-scenario-$(N)

scenarios: \
    run-bench-scenario-quick \
    run-bench-scenario-compound-small \
    run-bench-scenario-square \
    run-bench-scenario-wide \
    run-bench-scenario-tall \
    run-bench-scenario-chessboard \
    run-bench-scenario-gradient \
    run-bench-scenario-random \
    run-bench-scenario-photos \
    run-bench-scenario-compound-medium \
    run-bench-scenario-compound-large \
    run-bench-scenario-single

list-scenarios:
	@echo "usage:"
	@echo "  make run-bench-scenario <name>     (or: run-bench-scenario-<name>)"
	@echo "  make run-itk-scenario <name>       (or: run-itk-scenario-<name>)"
	@echo "  make scenarios                     run all"
	@echo
	@echo "names: $(SCENARIO_NAMES)"
	@$(foreach n,$(SCENARIO_NAMES), \
	    printf "\n%s (%d images)\n" "$(n)" $(words $($(call scen_var,$(n)))) ; \
	    for f in $($(call scen_var,$(n))); do echo "  $$f"; done ; )

.PHONY: run-bench-scenario run-itk-scenario \
        $(BENCH_TARGETS) $(ITK_TARGETS) \
        $(SCENARIO_NAMES) scenarios list-scenarios
