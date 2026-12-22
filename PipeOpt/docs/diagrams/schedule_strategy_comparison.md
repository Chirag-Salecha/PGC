

flowchart TB

&#x20;   A\["Pipeline Scheduling Strategies"] --> B\["GPipe"]

&#x20;   A --> C\["Simplified Non-Interleaved 1F1B"]



&#x20;   subgraph GP\["GPipe Scheduling"]

&#x20;       B --> D\["Forward Pass: Microbatch 1"]

&#x20;       D --> E\["Forward Pass: Microbatch 2"]

&#x20;       E --> F\["Continue Forward Passes"]

&#x20;       F --> G\["All Forward Passes Complete"]

&#x20;       G --> H\["Backward Passes Begin"]

&#x20;       H --> I\["Process Backward Passes for Microbatches"]

&#x20;       I --> J\["All Backward Passes Complete"]

&#x20;   end



&#x20;   subgraph FB\["Simplified 1F1B Scheduling"]

&#x20;       C --> K\["Warmup: Initial Forward Passes"]

&#x20;       K --> L\["Steady State Begins"]

&#x20;       L --> M\["Forward Pass for a Microbatch"]

&#x20;       M --> N\["Backward Pass for an Earlier Microbatch"]

&#x20;       N --> O\["Continue Alternating Forward and Backward"]

&#x20;       O --> P\["Cooldown: Finish Remaining Backward Passes"]

&#x20;   end



