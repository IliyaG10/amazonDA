# Values such as Q are passed through the environment, not inserted into shell commands.
.DEFAULT_GOAL := help
.NOTPARALLEL:
ACTIONS := help setup download data split prepare embed train train-c2 train-e phase36 phase37 test compare search find suggest status all smoke
.PHONY: $(ACTIONS)
# Keep literal dollar signs in query strings and never expand them as make functions.
override Q := $(value Q)
export Q
$(ACTIONS):
	@bash ./run.sh $@
