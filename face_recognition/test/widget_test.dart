// This is a basic Flutter widget test.
//
// To perform an interaction with a widget in your test, use the WidgetTester
// utility in the flutter_test package. For example, you can send tap and scroll
// gestures. You can also use WidgetTester to find child widgets in the widget
// tree, read text, and verify that the values of widget properties are correct.

import 'package:flutter_test/flutter_test.dart';

import 'package:face_recognition/main.dart';

void main() {
  testWidgets('Face Recognition App smoke test', (WidgetTester tester) async {
    // Build our app and trigger a frame.
    await tester.pumpWidget(const FaceAttendanceApp());

    // Verify that the app loads with the correct title
    expect(find.text('Face Recognition Attendance'), findsOneWidget);
    
    // Verify that the status shows initializing
    expect(find.textContaining('Initializing'), findsOneWidget);
  });
}
