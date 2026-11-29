Each feature group is built by its own module, at each checkpoint, from the cleaned flights, the raw schedule and the weather observations. Every value carries an as-of timestamp that must be at or before T, so the groups differ in how much of their information is fixed in advance and how much changes as the checkpoint moves closer to departure.

| Group | What it describes | Examples | Changes with T? |
|---|---|---|---|
| G1 Schedule | The flight as published in the timetable | Local hour, day, month, holiday distance, carrier, route, distance, block time | No |
| G2 History | How often similar flights were late in the past | Smoothed late rates by carrier, origin, route and carrier × origin × hour, up to the previous day | Only at day boundaries |
| G3 Congestion | What is happening at the origin airport right now | Departures, late share and mean delay in the last 3 h; overdue departures | Yes |
| G4 Weather | The latest airport weather report | Wind, gusts, visibility, ceiling, precipitation, thunderstorms, snow, report age | Yes |
| G5 Rotation | The aircraft's previous flights | Inbound slack, whether the previous flight has departed or arrived, its delays | Yes, strongly |
