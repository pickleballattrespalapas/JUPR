# Homepage events

For an event request, confirm the selected club and environment. Open **Admin → Manage homepage events** (`/admin/website?tab=events`). Existing club website permissions apply. Keep staging work on staging.

## Add events on request

- **Add event** lets staff enter a single listing. Leave the link empty for drop-in play.
- **Add from PCS** reads the selected club’s current tournaments once when clicked. Choose a tournament to copy its name, start date and registration link. Add a start time if known.
- **Paste from ChatGPT** accepts a batch of CourtReserve events. The editor includes a copyable prompt.

For example, ask ChatGPT to “Use CourtReserve to add this Saturday’s Moneyball and next week’s camps to the Tres Palapas staging homepage draft. Feature Moneyball. Leave the draft unpublished.”

When doing this for staff, look up only the requested dates and events in the authorized CourtReserve session. Check each public registration URL, date and time. If access is unavailable, request a public event link or the missing event information. Skip ambiguous entries and report them. Keep rosters, staff links, login information and private notes out of PCS. No changes in CourtReserve are necessary.

Paste plain text in the event editor, with one event per line, no header, separated by pipes or tabs.

```text
YYYY-MM-DD | HH:mm | Title | Public link | Level | Price | Short description
```

Use the club’s local time in 24-hour format. The first four fields are required for imports. Accept direct CourtReserve links of the form `https://app.courtreserve.com/Online/Events/Public/{club}/{event}` or the corresponding `Details` URL. The mobileapp.courtreserve.com host also works. Keep the alphanumeric event code and optional numeric resId exactly as shown on the verified public event page. Other query parameters and shortened links are rejected.

Review the additions and updates, then **Apply to draft**. The same club and event numbers on the same date identify a listing. Reimporting preserves featured placement, custom expiration and blank optional fields. A different date creates another occurrence. For a reschedule to a different day, edit the original listing directly. Remove cancellations manually.

Use **Edit** to feature a listing or set an earlier registration cutoff. Check **Preview draft** and **Save draft**. Publish only when requested and after verifying the entire saved website draft, including any unrelated pending edits. A stale revision requires reloading the latest draft and reapplying edits.

## Display and operating cost

The published website document contains up to 40 listings. The homepage shows five at a time, featured first, then in date order. Private tournament links stay out of homepage navigation. Timed listings disappear at their start by default. Date-only listings disappear at the end of the club day. An explicit **Hide after** overrides either rule. Expiry hides the listing without deleting its stored public details. Use **Clear expired** and save the draft to make space.

There is no CourtReserve integration running inside PCS. Website requests use the existing site document and website shell. The visitor’s browser updates the visible list locally when an event expires. Published listings are snapshots, so changes and cancellations require an explicit edit and publication.
