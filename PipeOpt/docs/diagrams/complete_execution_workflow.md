

flowchart TD

&#x20;   A\["Start PipeOpt"] --> B\["Load User Configuration"]



&#x20;   B --> C\["Configure Pipeline Stages and Microbatches"]

&#x20;   C --> D\["Configure Stage Times and Communication Delay"]

&#x20;   D --> E\["Configure Memory Budget"]



&#x20;   E --> F\["Pipeline Simulation"]

&#x20;   F --> G\["Run GPipe Scheduler"]

&#x20;   F --> H\["Run Simplified 1F1B Scheduler"]



&#x20;   G --> I\["Validate Generated Schedules"]

&#x20;   H --> I



&#x20;   I --> J\["Calculate Makespan, Utilization and Idle Time"]



&#x20;   E --> K\["Memory Analysis"]

&#x20;   K --> L\["Estimate Activation Memory"]



&#x20;   J --> M\["Microbatch Optimizer"]

&#x20;   L --> M



&#x20;   M --> N\["Select Best Feasible Simulated Configuration"]



&#x20;   B --> O\["Single-GPU Benchmarking"]

&#x20;   O --> P\["Run Experiments for Different Microbatch Sizes"]

&#x20;   P --> Q\["Measure Throughput, Time and Peak Allocated Memory"]

&#x20;   Q --> R\["Save Experimental Results"]



&#x20;   N --> S\["Collect Simulation Results"]

&#x20;   J --> S

&#x20;   L --> S

&#x20;   R --> T\["Collect GPU Benchmark Results"]

&#x20;   S --> U\["Results and Visualization"]

&#x20;   T --> U



&#x20;   U --> V\["CSV Files, Graphs and Experiment Reports"]

&#x20;   V --> W\["End"]



