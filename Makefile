PATTERNS := $(wildcard patterns/*/)

.PHONY: all clean $(PATTERNS)

all: $(PATTERNS)

$(PATTERNS):
	$(MAKE) -C $@

clean:
	@for d in $(PATTERNS); do $(MAKE) -C $$d clean; done
	rm -rf results/*.csv results/*.png
