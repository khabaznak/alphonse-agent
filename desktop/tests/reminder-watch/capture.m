// Test-only WKWebView capture. No system screenshot or Accessibility permission.
#import <WebKit/WebKit.h>
#import <AppKit/AppKit.h>

@interface WKWebView (FixtureProcess)
- (pid_t)_webProcessIdentifier;
@end

void capture(WKWebView *view, const char *stem) {
    NSString *path = [NSString stringWithUTF8String:stem];
    WKSnapshotConfiguration *config = [WKSnapshotConfiguration new];
    config.snapshotWidth = @(view.bounds.size.width / view.window.backingScaleFactor);
    [view takeSnapshotWithConfiguration:config completionHandler:^(NSImage *image, NSError *error) {
        if (!image || error) return;
        NSBitmapImageRep *bitmap = [NSBitmapImageRep imageRepWithData:image.TIFFRepresentation];
        [[bitmap representationUsingType:NSBitmapImageFileTypePNG properties:@{}]
            writeToFile:[path stringByAppendingString:@".png"] atomically:YES];
        if ([view respondsToSelector:@selector(_webProcessIdentifier)]) {
            [@(view._webProcessIdentifier).stringValue writeToFile:[path stringByAppendingString:@".pid"]
                atomically:YES encoding:NSUTF8StringEncoding error:nil];
        }
    }];
}
