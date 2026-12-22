

flowchart TD

&#x20;   A\["Start Memory Analysis"] --> B\["Select Scheduling Strategy"]

&#x20;   B --> C\["Generate Pipeline Schedule"]

&#x20;   C --> D\["Process Tasks Stage by Stage"]



&#x20;   D --> E{"Task Direction?"}



&#x20;   E -->|Forward| F\["Allocate and Retain Activation"]

&#x20;   E -->|Backward| G\["Release Retained Activation"]



&#x20;   F --> H\["Update Current Retained Activation Count"]

&#x20;   G --> H



&#x20;   H --> I\["Track Peak Retained Activations"]

&#x20;   I --> J{"More Tasks?"}



&#x20;   J -->|Yes| D

&#x20;   J -->|No| K\["Calculate Peak Activation Count per Stage"]



&#x20;   K --> L\["Apply Activation Memory per Microbatch"]

&#x20;   L --> M\["Estimate Peak Memory per Stage"]

&#x20;   M --> N\["Provide Memory Estimates to Optimizer"]



