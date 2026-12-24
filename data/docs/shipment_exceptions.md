# Shipment Exceptions

A shipment exception is any event that stops a shipment from moving on its planned schedule. Exceptions are raised automatically from scan data or manually by hub staff.

## Exception codes

- EX-01 Package missing: the package was not scanned at the expected hub.
- EX-02 Damaged in transit: visible damage recorded at a scan point.
- EX-03 Address issue: the delivery address is incomplete or cannot be found.
- EX-04 Route deviation: the vehicle left its planned route by more than 15 km.
- EX-05 Customs hold: the shipment is held for customs clearance.

## Response times

An EX-01 package missing exception triggers a hub-wide search that must start within 2 hours. If the package is not found within 48 hours, it is declared lost and the claims process starts automatically.

An EX-04 route deviation is escalated to the security team when the vehicle has been off route for more than 30 minutes or when the cargo value exceeds 10 lakh rupees. The security team contacts the driver and, if there is no response within 15 minutes, alerts local police.

## Customer notification

Customers are notified by email and SMS within 1 hour of any exception being raised. Notifications include the exception code, the last known location and the expected next update time. Customers on the Premium service level also receive a call from their account manager.

## Closing an exception

An exception is closed when the shipment resumes normal movement or when a final outcome (delivered, returned, or declared lost) is recorded. Hub managers review all exceptions older than 72 hours in a daily stand-up meeting.
