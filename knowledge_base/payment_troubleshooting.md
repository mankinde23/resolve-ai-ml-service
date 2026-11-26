# Payment Processing Troubleshooting

## Payment service outage

When payment processing is unavailable:

1. Confirm whether the issue affects one user, multiple users, or all users.
2. Check the payment provider's service status.
3. Review recent application deployments and configuration changes.
4. Inspect payment gateway response codes and application logs.
5. Check connectivity between the application and payment provider.
6. Determine whether transactions are failing, delayed, or duplicated.
7. Escalate widespread production payment failures to the responsible engineering team.

Do not manually retry transactions without checking their existing status.
Duplicate payment attempts can create financial discrepancies.

## Failed payment transactions

For individual failed transactions:

1. Record the transaction reference.
2. Check the gateway response code.
3. Confirm whether the payment was authorised, declined, pending, or reversed.
4. Verify that the application received the provider's callback.
5. Avoid collecting or exposing full card numbers or authentication secrets.

Escalate suspected duplicate charges or unauthorised transactions.