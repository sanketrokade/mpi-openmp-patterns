CC      ?= mpicc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11

TARGET  := reduction
SRC     := reduction.c

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $< -lm

clean:
	rm -f $(TARGET) *.o results.csv
